"""Extract operation handler.

Handles entity extraction (NER, RE) from text and images.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sie_sdk._msgpack import packb as pack_msgpack

from sie_server.core.inference_output import ExtractOutput
from sie_server.core.worker.handlers.base import OperationHandler, make_hashable

if TYPE_CHECKING:
    from sie_server.adapters.base import ModelAdapter
    from sie_server.core.batcher import HasCost
    from sie_server.core.worker.types import RequestMetadata
    from sie_server.types.inputs import Item
    from sie_server.types.responses import Classification, DetectedObject, Relation


def _ordered_key(value: dict[str, Any]) -> Any:
    """Batching key that keeps object key order.

    Requests in one group all run with the first request's options and
    schema, and key order can be part of their meaning (named label groups,
    schema properties). Requests that differ only in order must therefore
    land in different groups. The msgpack encoding is the key the queue
    executor already uses for the same purpose.
    """
    try:
        return pack_msgpack(value, use_bin_type=True)
    except (TypeError, ValueError):
        # Wire requests always encode; keep the old key for anything else.
        return make_hashable(value)


class ExtractHandler(OperationHandler[ExtractOutput]):
    """Handler for extract (NER, RE) operations.

    Supports:
    - Entity extraction with configurable labels
    - Structured extraction with output schema
    - Optional instructions for instruction-tuned models
    """

    def make_config_key(self, metadata: RequestMetadata) -> tuple[Any, ...]:
        """Create config key for batching extract requests.

        Items with the same (labels, output_schema, instruction, options) can be batched together.

        Args:
            metadata: Request metadata.

        Returns:
            Hashable tuple for grouping.
        """
        # Label order is part of the model input for label-conditioned extractors.
        labels_key = tuple(metadata.labels) if metadata.labels else None
        schema_key = _ordered_key(metadata.output_schema) if metadata.output_schema is not None else None
        options_key = _ordered_key(metadata.options) if metadata.options else None
        return (
            labels_key,
            schema_key,
            metadata.instruction,
            options_key,
        )

    def run_inference(
        self,
        adapter: ModelAdapter,
        items: list[Item],
        config_key: tuple[Any, ...],
        prepared_items: list[HasCost] | None,
        metadata_list: list[RequestMetadata],
    ) -> ExtractOutput:
        """Run extract inference.

        Args:
            adapter: The model adapter.
            items: Items to extract from.
            config_key: Config key tuple.
            prepared_items: Pre-processed items.
            metadata_list: Metadata (unused for extract).

        Returns:
            ExtractOutput with entities.
        """
        return adapter.extract(items, **self._arguments(config_key, metadata_list), prepared_items=prepared_items)

    @staticmethod
    def _arguments(config_key: tuple[Any, ...], metadata_list: list[RequestMetadata]) -> dict[str, Any]:
        """The ``extract`` arguments of one configuration."""
        labels_tuple, _schema_key, instruction, _options_key = config_key
        # Read original options from metadata like encode and score do: the
        # config key turns nested lists and objects into tuples, which would
        # hand adapters a lossy copy of structured options.
        return {
            "labels": list(labels_tuple) if labels_tuple else None,
            "output_schema": metadata_list[0].output_schema,
            "instruction": instruction,
            "options": metadata_list[0].options or None,
        }

    def prime(
        self,
        adapter: ModelAdapter,
        groups: list[tuple[list[Item], tuple[Any, ...], list[RequestMetadata]]],
    ) -> None:
        """Hand an adapter every extract configuration of a batch before the per-configuration calls.

        A batch can hold requests with different labels, schemas or options;
        each configuration gets its own ``extract`` call. An adapter that can
        work on all of them at once (one forward pass for every row, say)
        declares ``prime_extract_groups``; it receives the ``items`` and the
        ``extract`` arguments of each configuration, in the order the calls
        will follow. Adapters without the method are left alone.

        Args:
            adapter: The model adapter.
            groups: For each configuration: its items, its config key and its
                requests' metadata.
        """
        hook = getattr(adapter, "prime_extract_groups", None)
        if not callable(hook) or len(groups) < 2:
            return
        hook(
            [
                {"items": items, **self._arguments(config_key, metadata_list)}
                for items, config_key, metadata_list in groups
            ]
        )

    def slice_output(self, output: ExtractOutput, index: int) -> ExtractOutput:
        """Extract single item from batched extract output.

        Args:
            output: Batched output.
            index: Index to extract.

        Returns:
            Single-item ExtractOutput.
        """
        classifications = [output.classifications[index]] if output.classifications is not None else None
        relations = [output.relations[index]] if output.relations is not None else None
        objects = [output.objects[index]] if output.objects is not None else None
        data = [output.data[index]] if output.data is not None else None
        errors = [output.errors[index]] if output.errors is not None else None
        # Unit-meter counts are positional like ``entities``; slice them with
        # the item so fused cross-request batches keep each doc's real token
        # count attributed to the right work item (see EncodeHandler).
        counts = output.input_token_counts
        sliced_counts = [counts[index]] if counts is not None and 0 <= index < len(counts) else None
        # Per-item page counts are positional like token counts (see above):
        # slice them with the item so the parse/OCR page dimension (§7) stays
        # attributed to the right work item under cross-request fusion.
        pages = output.pages
        sliced_pages = [pages[index]] if pages is not None and 0 <= index < len(pages) else None
        output_counts = output.output_token_counts
        sliced_output_counts = (
            [output_counts[index]] if output_counts is not None and 0 <= index < len(output_counts) else None
        )
        return ExtractOutput(
            entities=[output.entities[index]],
            classifications=classifications,
            relations=relations,
            objects=objects,
            data=data,
            errors=errors,
            batch_size=1,
            input_token_counts=sliced_counts,
            pages=sliced_pages,
            output_token_counts=sliced_output_counts,
        )

    def assemble_output(
        self,
        partials: dict[int, ExtractOutput],
        batch_size: int,
    ) -> ExtractOutput:
        """Assemble partial outputs into full extract output.

        Args:
            partials: Dict mapping index to single-item output.
            batch_size: Total batch size.

        Returns:
            Full ExtractOutput.
        """
        if not partials:
            return ExtractOutput(entities=[], batch_size=0)

        entities = [partials[i].entities[0] for i in range(batch_size)]

        # Reassemble classifications if any partial has them
        has_classifications = any(p.classifications is not None for p in partials.values())
        classifications: list[list[Classification]] | None = None
        if has_classifications:
            classifications = []
            for i in range(batch_size):
                p_cls = partials[i].classifications
                classifications.append(p_cls[0] if p_cls is not None else [])

        # Reassemble relations if any partial has them
        has_relations = any(p.relations is not None for p in partials.values())
        relations: list[list[Relation]] | None = None
        if has_relations:
            relations = []
            for i in range(batch_size):
                p_rel = partials[i].relations
                relations.append(p_rel[0] if p_rel is not None else [])

        # Reassemble objects if any partial has them
        has_objects = any(p.objects is not None for p in partials.values())
        objects: list[list[DetectedObject]] | None = None
        if has_objects:
            objects = []
            for i in range(batch_size):
                p_obj = partials[i].objects
                objects.append(p_obj[0] if p_obj is not None else [])

        # Reassemble structured data if any partial has it
        has_data = any(p.data is not None for p in partials.values())
        data: list[dict[str, Any]] | None = None
        if has_data:
            data = []
            for i in range(batch_size):
                p_data = partials[i].data
                data.append(p_data[0] if p_data is not None else {})

        # Unlike unit counts, item errors may cover only failed positions.
        # Preserve successful siblings as None entries in the aligned list.
        has_errors = any(p.errors is not None for p in partials.values())
        errors = None
        if has_errors:
            errors = []
            for i in range(batch_size):
                partial_errors = partials[i].errors
                errors.append(partial_errors[0] if partial_errors is not None else None)

        # Reassemble per-item unit counts (see slice_output). All-or-nothing:
        # a partial without a count means the meter cannot attribute the item
        # exactly, so no counts are surfaced (they are absent rather than
        # under-counted).
        assembled_counts: list[int] = []
        for i in range(batch_size):
            partial_counts = partials[i].input_token_counts
            if not (isinstance(partial_counts, list) and len(partial_counts) == 1):
                assembled_counts = []
                break
            assembled_counts.append(partial_counts[0])

        # Reassemble per-item page counts (same all-or-nothing contract as the
        # token counts): a partial missing its page count means the parse
        # dimension cannot be attributed exactly, so no pages are surfaced.
        assembled_pages: list[int] = []
        for i in range(batch_size):
            partial_pages = partials[i].pages
            if not (isinstance(partial_pages, list) and len(partial_pages) == 1):
                assembled_pages = []
                break
            assembled_pages.append(partial_pages[0])

        # Generated-token counts follow the same all-or-nothing contract.
        assembled_output_counts: list[int] = []
        for i in range(batch_size):
            partial_output_counts = partials[i].output_token_counts
            if not (isinstance(partial_output_counts, list) and len(partial_output_counts) == 1):
                assembled_output_counts = []
                break
            assembled_output_counts.append(partial_output_counts[0])

        return ExtractOutput(
            entities=entities,
            classifications=classifications,
            relations=relations,
            objects=objects,
            data=data,
            errors=errors,
            batch_size=batch_size,
            input_token_counts=assembled_counts or None,
            pages=assembled_pages or None,
            output_token_counts=assembled_output_counts or None,
        )

    @classmethod
    def format_output(cls, output: ExtractOutput) -> list[dict[str, Any]]:
        """Convert ExtractOutput to per-item dicts for API response.

        A missing entity, relation or object score defaults to 1.0, as in the
        HTTP response, so queue results carry the same required fields.
        """
        results: list[dict[str, Any]] = []
        for i, ents in enumerate(output.entities):
            item: dict[str, Any] = {"entities": [{"score": 1.0, **entity} for entity in ents]}
            if output.classifications is not None:
                item["classifications"] = list(output.classifications[i])
            else:
                item["classifications"] = []
            if output.relations is not None:
                item["relations"] = [{"score": 1.0, **relation} for relation in output.relations[i]]
            else:
                item["relations"] = []
            if output.objects is not None:
                item["objects"] = [{"score": 1.0, **obj} for obj in output.objects[i]]
            else:
                item["objects"] = []
            if output.data is not None:
                item["data"] = output.data[i]
            else:
                item["data"] = {}
            if output.errors is not None:
                error = output.errors[i]
                if error is not None:
                    item["error"] = {"code": error.code, "message": error.message}
            results.append(item)
        return results
