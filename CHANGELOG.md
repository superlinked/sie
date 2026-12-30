# Changelog

## [0.15.0](https://github.com/superlinked/sie/compare/v0.14.1...v0.15.0) (2026-12-27)


### ⚠ BREAKING CHANGES

* some setups need a change before the upgrade. The steps are in COMPATIBILITY.md under "Upgrading to 0.15.0".
    - Helm chart: `workers.common.workerSidecar.probes.enabled` is `true` by default ([#1435](https://github.com/superlinked/sie/issues/1435))
    - `sie-mcp`: `SIE_MCP_PUBLIC_URL` must have the form `scheme://host[:port]` (#1492)
    - `sie-config`: a store that cannot be read is an error, no longer an empty store (#1492)
    - SDKs: `score()` raises when scores are missing, `SIEAsyncClient` uses `HTTP_PROXY` and `HTTPS_PROXY`, `S3Backend.exists()` raises when S3 refuses the request, and in TypeScript `getPool()`, `deletePool()` and `watch()` raise their failures, and `generate()` tries again for up to 15 minutes when the server refuses the connection (#1491)
    - `sie-config`: a model config that gives a key twice, or a model ID that the store cannot hold, is refused (#1492)
    - Integrations: the Python LlamaIndex embeddings refuse unknown arguments, the sparse functions for Chroma and Haystack return the types of these libraries, and some host libraries need a newer version (#1493)
    - Server: behind the gateway, a request without the text, image or audio that its model needs gets `400` `INVALID_INPUT` instead of `500` `inference_error` (#1497)
    - Server: a `pattern` without `^` and `$` in a JSON schema matches a part of the text on XGrammar (#1444), and `Qwen/Qwen3.5-4B` refuses lookaheads (#1445)

### Features

* **ci:** publish an SBOM and third-party notices with each release ([#1421](https://github.com/superlinked/sie/issues/1421)) ([bd4d673](https://github.com/superlinked/sie/commit/bd4d6731e6f859f8f2b0c4aeb3eff84ef713bac3))
* **models:** add superlinked/policy-vector-v3, 24 content policies in one pass ([#1495](https://github.com/superlinked/sie/issues/1495)) ([c78a7be](https://github.com/superlinked/sie/commit/c78a7be58943264120c1028a5db5e9473fca339e))
* **models:** serve the BGE v1.5 models under their plain names ([#1484](https://github.com/superlinked/sie/issues/1484)) ([dc16c51](https://github.com/superlinked/sie/commit/dc16c51da00ac0babed694e203d602ad56c605c2))
* **server:** run Qwen3.5-4B grammar requests on XGrammar ([#1445](https://github.com/superlinked/sie/issues/1445)) ([c4aa7fb](https://github.com/superlinked/sie/commit/c4aa7fba990154ed53a99119033bd6d135d4964d))


### Bug Fixes

* **bge-m3:** download only the files the model reads ([#1479](https://github.com/superlinked/sie/issues/1479)) ([425985e](https://github.com/superlinked/sie/commit/425985ea9770cada65ab3922913bac333d138d94))
* **config:** warn about every start and model that 0.17.0 refuses ([#1504](https://github.com/superlinked/sie/issues/1504)) ([748d1ea](https://github.com/superlinked/sie/commit/748d1ea2f8e21cf5e2bf0db7a74d5da536d0036a))
* **config:** warn at the start when other machines can reach the service without a token ([#1494](https://github.com/superlinked/sie/issues/1494)) ([1c0cdd7](https://github.com/superlinked/sie/commit/1c0cdd7498c55c75cc5ad4b3451439c16af7ba52))
* **gateway:** fail a generation whose first chunk was lost ([#1471](https://github.com/superlinked/sie/issues/1471)) ([0e21d3d](https://github.com/superlinked/sie/commit/0e21d3d04254a90c6f027f6a483e02faaa50edb4))
* **helm,sidecar:** count a worker as ready only when the gateway can send it work ([#1435](https://github.com/superlinked/sie/issues/1435)) ([56dce9d](https://github.com/superlinked/sie/commit/56dce9d7f7180a1204c26c48a55dff152fedb07e))
* **integrations:** make the packages work with the libraries they extend ([#1493](https://github.com/superlinked/sie/issues/1493)) ([b98e396](https://github.com/superlinked/sie/commit/b98e396bf9ffee453d1c82d15227e75e5a2b9479))
* **models:** keep expensive KnowLine requests from waiting behind cheaper ones ([#1454](https://github.com/superlinked/sie/issues/1454)) ([f68ca6f](https://github.com/superlinked/sie/commit/f68ca6f87c0625b680c0bf747248541dbe41af69))
* read whole documents in sie-mcp and keep stored models in sie-config ([#1492](https://github.com/superlinked/sie/issues/1492)) ([b5cb619](https://github.com/superlinked/sie/commit/b5cb619671802e09b339ce1acc76877c7b0ce598))
* **sdk:** end every call at its timeout, survive lost connections and return every job result ([#1491](https://github.com/superlinked/sie/issues/1491)) ([c3fbf40](https://github.com/superlinked/sie/commit/c3fbf40473e18307dda54190a043d4cf409ba4e2))
* **sdk:** give each request of the sync client its own connection ([#1477](https://github.com/superlinked/sie/issues/1477)) ([e679b52](https://github.com/superlinked/sie/commit/e679b5271d0e037d52e381edab4e722cc6f2203a))
* **sdk:** send a video item as bytes when encoding ([#1461](https://github.com/superlinked/sie/issues/1461)) ([cdef203](https://github.com/superlinked/sie/commit/cdef203bcdbd56c515ed4d1a28d2b0a9c0488c2b))
* **server:** hot reload models whose name contains a slash ([#1483](https://github.com/superlinked/sie/issues/1483)) ([6ca5236](https://github.com/superlinked/sie/commit/6ca5236599b44f7d30ab91b2689ec2c7eb93888b))
* **server:** keep a stream alive while a strict tool call is held back ([#1502](https://github.com/superlinked/sie/issues/1502)) ([b8eef68](https://github.com/superlinked/sie/commit/b8eef687d610862529ccfab542487a5dd0faee9b))
* **server:** let llguidance enforce JSON schemas on the XGrammar backend ([#1444](https://github.com/superlinked/sie/issues/1444)) ([9fcf5f5](https://github.com/superlinked/sie/commit/9fcf5f58255e6d2d311496de4ae414ae3b360c6e))
* **server:** load a Qwen3.5 label-token model layer by layer ([#1474](https://github.com/superlinked/sie/issues/1474)) ([b59a0a9](https://github.com/superlinked/sie/commit/b59a0a923de7f8287df3611b16da33031138a4a1))
* **server:** report a missing text, image or audio as an invalid input ([#1497](https://github.com/superlinked/sie/issues/1497)) ([dddc090](https://github.com/superlinked/sie/commit/dddc0901bf98761a07955014608fc4f45ed0838b))
* **sie-ts-llamaindex:** encode query texts with isQuery ([#1442](https://github.com/superlinked/sie/issues/1442)) ([ef4b13b](https://github.com/superlinked/sie/commit/ef4b13bc2cbc646d442f1594ea7065bfb692291f))


### Performance Improvements

* **sglang:** build each new Outlines grammar once for all waiting requests ([#1429](https://github.com/superlinked/sie/issues/1429)) ([bb67bfc](https://github.com/superlinked/sie/commit/bb67bfcb08b6ddf4f204d2a31c38ce82a1d4ffb9))


### Documentation

* describe how to upgrade to 0.15.0 ([#1503](https://github.com/superlinked/sie/issues/1503)) ([bdb236f](https://github.com/superlinked/sie/commit/bdb236fd12570f50161491c411115c67eeebd720))

## [0.14.1](https://github.com/superlinked/sie/compare/v0.14.0...v0.14.1) (2026-12-25)


### Features

* **examples:** move from Perspective API to GLiGuard ([#1449](https://github.com/superlinked/sie/issues/1449)) ([c5fb298](https://github.com/superlinked/sie/commit/c5fb2982e5ce28148f2afea3def618ae315f8393))


### Bug Fixes

* **config:** leave out a stored profile whose stored parent was left out ([#1457](https://github.com/superlinked/sie/issues/1457)) ([183711a](https://github.com/superlinked/sie/commit/183711a38d45b8819323d5ba08e673f61a153695)), closes [#1436](https://github.com/superlinked/sie/issues/1436)
* **docling:** do not return a document read in part as a complete one ([#1466](https://github.com/superlinked/sie/issues/1466)) ([39b96e0](https://github.com/superlinked/sie/commit/39b96e070311cbbca6874364fa5f473a4316b997))
* **gateway:** limit the length of an item's error code and message ([#1456](https://github.com/superlinked/sie/issues/1456)) ([6f66236](https://github.com/superlinked/sie/commit/6f66236a4df0d5406e6aa1875b4ee596753e4df4))
* **gateway:** report a failed stream conversion as a server failure ([#1458](https://github.com/superlinked/sie/issues/1458)) ([dc5e306](https://github.com/superlinked/sie/commit/dc5e306859eeb6886427f861915ec95dc2e96eec))
* **mcp:** report text that could not be read or processed ([#1486](https://github.com/superlinked/sie/issues/1486)) ([46811d8](https://github.com/superlinked/sie/commit/46811d86cb2c5c48d619dbef5c97aa974a6fefad))
* **server:** keep a native server from deleting models of other programs ([#1447](https://github.com/superlinked/sie/issues/1447)) ([bd1ecf4](https://github.com/superlinked/sie/commit/bd1ecf4e4f0757139fd0ccadb5e3cbdc3281e238))
* **server:** keep gliner below 0.2.30 so that GLiFormer models load ([#1478](https://github.com/superlinked/sie/issues/1478)) ([c65b882](https://github.com/superlinked/sie/commit/c65b882aa3fa0f00be0c17b9eb2944e7eead655d))
* **server:** let the default bundle's resolved requirements install ([#1448](https://github.com/superlinked/sie/issues/1448)) ([68aa95b](https://github.com/superlinked/sie/commit/68aa95bb7b4dc8a132c5ea4b9fbde8a37715bfcf))
* **server:** load jina-reranker-v2-base-multilingual on Apple Silicon ([#1480](https://github.com/superlinked/sie/issues/1480)) ([d614733](https://github.com/superlinked/sie/commit/d6147337e81ed7e02b112d5a710ce6ac31f61a70))
* show worker values as text, keep schema references inside the schema, encode texts as text ([#1485](https://github.com/superlinked/sie/issues/1485)) ([6618a72](https://github.com/superlinked/sie/commit/6618a7262c35450e04de1e6d5fad0197935071e2))
* **sie-crewai:** require CrewAI 0.201 and name the model as it reads it ([#1487](https://github.com/superlinked/sie/issues/1487)) ([0a1fdd5](https://github.com/superlinked/sie/commit/0a1fdd50dd1847869ae413ca98bfd327ac3a9aff))
* **tools:** find the FlashInfer wheels of every GPU generation in mise run serve ([#1453](https://github.com/superlinked/sie/issues/1453)) ([3878741](https://github.com/superlinked/sie/commit/3878741c6a56756ffd72d3fe7eb2cbf9315e0dcb))


### Performance Improvements

* **docling:** skip cuDNN autotuning in docling's convolutions ([#1467](https://github.com/superlinked/sie/issues/1467)) ([952745a](https://github.com/superlinked/sie/commit/952745a15799217568465c6163384f6f681c8c01))

## [0.14.0](https://github.com/superlinked/sie/compare/v0.13.0...v0.14.0) (2026-12-23)


### ⚠ BREAKING CHANGES

* **helm:** gateway clients need the token from the Secret <fullname>-gateway-token. Set gateway.auth.mode=none and gateway.auth.generateToken=false, workers.auth.enabled=false, workers.networkPolicy.enabled=false and telemetry.enabled=true to restore the old defaults. The render fails until mcpEdge.clusterApiKey and placementApplier.clientToken name a gateway token, and while gateway or worker extraEnv sets a variable the chart now owns. See "Upgrading from 0.13.0 or earlier" in the chart README.
* **sie_gateway:** set SIE_AUTH_MODE=token with SIE_AUTH_TOKEN, or SIE_AUTH_MODE=none to keep the gateway open. Repeated Authorization headers that carry different tokens are refused with 401.
* **sie_server:** sie-server requires a token when it listens beyond loopback; set SIE_AUTH_MODE=none to serve without one. On loopback without authentication, a Host or Origin that does not name this machine gets 400; list the name in SIE_ALLOWED_HOSTS or turn on token authentication.
* sie-server and sie-server-rust listen on 127.0.0.1 by default; set SIE_SERVER_HOST=0.0.0.0 to serve other machines. Telemetry is off by default; set SIE_TELEMETRY_ENABLED=1 to send it.
* **gateway:** a binary that embeds the sie-gateway crate can no longer import from its internal modules. Import the item from `sie_gateway::composition` instead.
* **server:** refuse label-token configuration that cannot work as declared ([#1390](https://github.com/superlinked/sie/issues/1390))

### Features

* **docker:** publish the CPU server images for linux/arm64 as well as linux/amd64 ([#1233](https://github.com/superlinked/sie/issues/1233)) ([affe45a](https://github.com/superlinked/sie/commit/affe45a125ded4ed95e5ea71a9231246c60555f5))
* **examples:** tune a classifier on your labels and serve it ([#1418](https://github.com/superlinked/sie/issues/1418)) ([78fa261](https://github.com/superlinked/sie/commit/78fa2612a30b6e74845b8196a7e933bcc6645d11))
* **gateway:** answer decisions for a sealed model whose policy names its adapter ([#1423](https://github.com/superlinked/sie/issues/1423)) ([bdbb7e1](https://github.com/superlinked/sie/commit/bdbb7e1bd8a8acc49fb7ea555ed1ea2dc9a95dbc))
* **gateway:** constructors for the types a composition builds ([#1393](https://github.com/superlinked/sie/issues/1393)) ([6f3d0dd](https://github.com/superlinked/sie/commit/6f3d0dd47c944318916bfc5dbde303ebc2fd102e))
* **gateway:** export the work-item encoder for compositions ([#1381](https://github.com/superlinked/sie/issues/1381)) ([9007325](https://github.com/superlinked/sie/commit/9007325936692eb5a4e4fd69aae09fe65d21418d))
* **gateway:** one supported import path for compositions ([#1380](https://github.com/superlinked/sie/issues/1380)) ([22521f0](https://github.com/superlinked/sie/commit/22521f0e80a5df82644373ccc71109502ac55a14))
* **helm:** require gateway and worker tokens and limit worker ingress by default ([#1410](https://github.com/superlinked/sie/issues/1410)) ([e8343eb](https://github.com/superlinked/sie/commit/e8343eba7fcbfbd01c67b5247fcbf61cb3cf1835))
* **models:** add a fast profile with a larger KV pool to LightOnOCR-2-1B ([#1432](https://github.com/superlinked/sie/issues/1432)) ([8782a3d](https://github.com/superlinked/sie/commit/8782a3d9d975b60c5d231b66a6696a64c0a4dc26))
* **models:** give every model config its licence ([#1420](https://github.com/superlinked/sie/issues/1420)) ([6e2a28a](https://github.com/superlinked/sie/commit/6e2a28ac8d4685d202f3a0acb61d4f9a9f2fbb97))
* **sdk:** add a helper for two-stage decisions ([#1395](https://github.com/superlinked/sie/issues/1395)) ([9c80306](https://github.com/superlinked/sie/commit/9c80306f3317545540773dcc83db307219499934))
* **sdk:** add decisions method for /v1/decisions ([#1392](https://github.com/superlinked/sie/issues/1392)) ([b97e037](https://github.com/superlinked/sie/commit/b97e0372cca3172fcf68e64063aaad5fd4421f1e))
* **server,gateway:** report encode inputs cut to the model window ([#1062](https://github.com/superlinked/sie/issues/1062)) ([95482fc](https://github.com/superlinked/sie/commit/95482fc65fcf37d477d5ae31f54c0af04eed2bf3))
* **server:** serve Cloudflare/clef-flash typed decisions ([#1428](https://github.com/superlinked/sie/issues/1428)) ([f7fe2b4](https://github.com/superlinked/sie/commit/f7fe2b43d740d7806161e3b1eab58205b9e860c9))
* **server:** serve label-token models that read the rule from the prompt ([#1394](https://github.com/superlinked/sie/issues/1394)) ([ceeda21](https://github.com/superlinked/sie/commit/ceeda21946a85ac813bbbcd4f88e15c5554b7731))
* **server:** set softmax or sigmoid scoring per label-token adapter ([#1391](https://github.com/superlinked/sie/issues/1391)) ([94cd0c4](https://github.com/superlinked/sie/commit/94cd0c439c84c4ad65d01d172271ac885def345d))
* **sie_gateway:** require an explicit auth mode beyond loopback ([#1408](https://github.com/superlinked/sie/issues/1408)) ([6148933](https://github.com/superlinked/sie/commit/6148933fe3b49e3e315da7fc8af0d9995819ee9d))
* **sie_server:** require a token beyond loopback and check Host and Origin ([e2b1734](https://github.com/superlinked/sie/commit/e2b17349c99bc440b8ff1221fdb5916c0ba22687))
* turn telemetry off and bind loopback by default ([#1406](https://github.com/superlinked/sie/issues/1406)) ([242eb04](https://github.com/superlinked/sie/commit/242eb044b0271712969c05c64c1b9645776e97ec))


### Bug Fixes

* **config:** prevent generation aliases from switching LoRA sources on model replacement ([#1225](https://github.com/superlinked/sie/issues/1225)) ([7d9b78d](https://github.com/superlinked/sie/commit/7d9b78d9ae2f412782eff060f3062f534a7d46b3))
* **config:** send the whole model when the store holds only an added profile ([#1433](https://github.com/superlinked/sie/issues/1433)) ([f3cf4fa](https://github.com/superlinked/sie/commit/f3cf4fa1547215333fbd55aeb1b7974c5bef6b6d))
* **deps:** upgrade shipped packages with open critical and high advisories ([#1417](https://github.com/superlinked/sie/issues/1417)) ([cdeacab](https://github.com/superlinked/sie/commit/cdeacab10f3a059e56f2412412c1c5b7fa4a1a18))
* **gateway:** keep chat requests with a selected LoRA off remote fallback ([#1373](https://github.com/superlinked/sie/issues/1373)) ([f9f6b31](https://github.com/superlinked/sie/commit/f9f6b316a55c5dfefa8b44950eb2e8e68aded37b)), closes [#1143](https://github.com/superlinked/sie/issues/1143)
* **gateway:** return the weights version for decision questions with instructions ([#1398](https://github.com/superlinked/sie/issues/1398)) ([cc52fef](https://github.com/superlinked/sie/commit/cc52fef7a08a4f3e44f512f88d0aef8c6347be29))
* **helm:** keep sie.config.export.nonfinite in the collector pipelines ([#1370](https://github.com/superlinked/sie/issues/1370)) ([cef8edc](https://github.com/superlinked/sie/commit/cef8edc03f11d794840588631297cd6ed910200e))
* **helm:** warn in the install notes when access controls are off ([#1413](https://github.com/superlinked/sie/issues/1413)) ([173146c](https://github.com/superlinked/sie/commit/173146cc1a3fd949c568b7642a2e87ad65abde75))
* **release:** build the CPU sglang image for amd64 only ([#1419](https://github.com/superlinked/sie/issues/1419)) ([feb953f](https://github.com/superlinked/sie/commit/feb953fab3e74c9a2ddd72fe28f41f24c02e28f3))
* **sdk:** retry a job or batch submit the gateway refuses as busy ([#1396](https://github.com/superlinked/sie/issues/1396)) ([0a09951](https://github.com/superlinked/sie/commit/0a09951606fa40eb6dbb2ad2122f3dc453473d60))
* **server,examples:** complete the upgrade path to the 0.14.0 token default ([#1426](https://github.com/superlinked/sie/issues/1426)) ([4679d00](https://github.com/superlinked/sie/commit/4679d001c6e7c79ea27cbe98b75d236d7e97f928))
* **server:** find NumPy's BLAS at import so a snapshot cannot deadlock a model load ([#1411](https://github.com/superlinked/sie/issues/1411)) ([f22016a](https://github.com/superlinked/sie/commit/f22016afeed8c302283c033c32cb3e2c53bf4802))
* **server:** match the gateway refusal for invalid X-SIE-Remote headers ([#1372](https://github.com/superlinked/sie/issues/1372)) ([1b65acb](https://github.com/superlinked/sie/commit/1b65acb50a239fad2ab864a748be87f18b8e5fd2)), closes [#1143](https://github.com/superlinked/sie/issues/1143)
* **server:** refuse a LoRA that is proven broken instead of answering LORA_LOADING ([#1383](https://github.com/superlinked/sie/issues/1383)) ([0e7a15b](https://github.com/superlinked/sie/commit/0e7a15bc6730ae625ac803495363782337e0e3de))
* **server:** refuse label-token configuration that cannot work as declared ([#1390](https://github.com/superlinked/sie/issues/1390)) ([9e09a68](https://github.com/superlinked/sie/commit/9e09a68516d2f15c7166c06bae136b914410e918))
* **server:** refuse unknown adapter_config.json fields in the cross-encoder LoRA runtime ([#1378](https://github.com/superlinked/sie/issues/1378)) ([7a5617e](https://github.com/superlinked/sie/commit/7a5617ee6655c794a96fd01426e5e24c0132a23e))
* **server:** report the offending LoRA selector in Decisions errors ([#1374](https://github.com/superlinked/sie/issues/1374)) ([44d68c7](https://github.com/superlinked/sie/commit/44d68c74d5e3653596b080073cea0f4a2c7153d5)), closes [#1143](https://github.com/superlinked/sie/issues/1143)
* **server:** serve label-token models behind a long shared prefix ([#1431](https://github.com/superlinked/sie/issues/1431)) ([df71286](https://github.com/superlinked/sie/commit/df7128672f45df2f2aad373eee0fb6aea97a15b6))
* **sie_server:** accept only ASCII digits in a Host or Origin port ([#1412](https://github.com/superlinked/sie/issues/1412)) ([d2d1800](https://github.com/superlinked/sie/commit/d2d1800de6437ad66139ea5032cfd23970f01bf9))
* **sie-ts-chroma:** encode Chroma query texts with isQuery ([#1375](https://github.com/superlinked/sie/issues/1375)) ([ff13deb](https://github.com/superlinked/sie/commit/ff13deb06f507950f34b069642c3f4ec4effbdd0))


### Performance Improvements

* **sglang:** reuse the token mask of each Outlines grammar state ([#1427](https://github.com/superlinked/sie/issues/1427)) ([b9759ff](https://github.com/superlinked/sie/commit/b9759ff2badbf8a456ee5195d50db4b1b15e6006))


### Code Refactoring

* **gateway:** expose only the composition module and run() ([#1399](https://github.com/superlinked/sie/issues/1399)) ([5d6bed9](https://github.com/superlinked/sie/commit/5d6bed96bb2c347b211e8a5b64764a13f9a2c03f))

## [0.13.0](https://github.com/superlinked/sie/compare/v0.12.0...v0.13.0) (2026-12-16)


### ⚠ BREAKING CHANGES

* **sdk:** wait_for_capacity=False now applies to 503 MODEL_LOADING and 503 RESOURCE_EXHAUSTED in every call, so the SDK raises ModelLoadingError or ResourceExhaustedError at once instead of waiting. A wait that would pass the end of provision_timeout_s is clamped to the remaining budget and followed by one final attempt. With 50 ms or less of the budget left, the SDK raises at once.
* **gateway:** a worker's context_exceeded or INPUT_TOO_LONG refusal on /v1/chat/completions, /v1/completions and /v1/generate/{model}, buffered and streamed, changes error.type from context_length_exceeded to invalid_request_error. An INPUT_TOO_LONG item or inner error on /v1/embeddings, /v1/moderations, /v1/audio/transcriptions and /v1/audio/speech changes error.code from invalid_request to context_length_exceeded. The TypeScript SDK's SIEStreamError.errorType for these stream errors changes from context_length_exceeded to invalid_request_error.
* **wire:** the TypeScript EncodeOptions.outputDtype now takes OutputDType, which leaves out bfloat16. Callers that pass bfloat16, or any value typed as DType, as outputDtype no longer compile. The server already refused bfloat16 with 400, so no request that used to succeed is affected. Type the value as OutputDType. The outputDtype option of the LangChain and LlamaIndex TypeScript integrations is narrowed the same way.

### Features

* **config:** stamp adapter surfaces on config exports, deltas and the epoch ([#1265](https://github.com/superlinked/sie/issues/1265)) ([2b36ee1](https://github.com/superlinked/sie/commit/2b36ee1922ecf96b43321ec6affdcd121506592a))
* **examples:** compare classifiers on a folder of labelled texts ([#1268](https://github.com/superlinked/sie/issues/1268)) ([befd04f](https://github.com/superlinked/sie/commit/befd04f2f8780cb4effcc027725b0df496e055fc))
* **examples:** compare entity extractors on a folder of labelled spans ([#1284](https://github.com/superlinked/sie/issues/1284)) ([2303bef](https://github.com/superlinked/sie/commit/2303beff3599183ac353fc5fafdd477d26c21f64))
* **examples:** compare OCR models on a folder of images with reference texts ([#1292](https://github.com/superlinked/sie/issues/1292)) ([0e9071a](https://github.com/superlinked/sie/commit/0e9071a71e20fe4f2a4e83e9ae371a4dd97f4d97))
* **examples:** compare the recommended and named models in one table ([#1239](https://github.com/superlinked/sie/issues/1239)) ([c54c581](https://github.com/superlinked/sie/commit/c54c58169248d43d1b9cdb4c3803d8eab2f3b8aa))
* **examples:** score a model on a local folder in the BEIR layout ([#1236](https://github.com/superlinked/sie/issues/1236)) ([7b90dac](https://github.com/superlinked/sie/commit/7b90dac678a6922331ba9be2e1f32f20a28ee7e5))
* **examples:** turn chat orders into catalog order lines ([#1257](https://github.com/superlinked/sie/issues/1257)) ([3905799](https://github.com/superlinked/sie/commit/3905799e5abc4c8c7fbc904c2df39b7a689efef9))
* **gateway:** AppState constructor with defaults for compositions ([#1280](https://github.com/superlinked/sie/issues/1280)) ([87a69cc](https://github.com/superlinked/sie/commit/87a69cc9d518958ac221d0d9ae01cbf21ccdfe04))
* **gateway:** defaults and a constructor for the queue result types ([#1295](https://github.com/superlinked/sie/issues/1295)) ([cadc8fb](https://github.com/superlinked/sie/commit/cadc8fb765e5d0954271b0b1ef0e6b90a17cbb9c))
* **gateway:** route decision models by adapter surfaces ([#1269](https://github.com/superlinked/sie/issues/1269)) ([131ea5b](https://github.com/superlinked/sie/commit/131ea5be80a8c30638793778a5f0994f2fe1c0b1))
* **gateway:** serve OpenAI moderations from guard models ([#1215](https://github.com/superlinked/sie/issues/1215)) ([1c479e5](https://github.com/superlinked/sie/commit/1c479e5d063e91dc8773f29ec553188b57984ba1))
* **github:** add an issue form for model requests ([#1256](https://github.com/superlinked/sie/issues/1256)) ([2bc7ee1](https://github.com/superlinked/sie/commit/2bc7ee18f915f736f0ae36eba0da0bc4bb6b0916))
* **mcp:** default VL-OCR to a model SIE Serverless keeps loaded ([#1237](https://github.com/superlinked/sie/issues/1237)) ([18af2b7](https://github.com/superlinked/sie/commit/18af2b7ca63c4b9da95af21e737b388f270e2a86))
* **mcp:** describe sie-mcp for the MCP registry as a local server ([#1262](https://github.com/superlinked/sie/issues/1262)) ([c289986](https://github.com/superlinked/sie/commit/c289986a7f09e53b2fbf61c92b8cfa860ecfb93d))
* **mcp:** give each extracted entity the page it starts on ([#1230](https://github.com/superlinked/sie/issues/1230)) ([e302d8a](https://github.com/superlinked/sie/commit/e302d8a4d21bff8f60e801eb516033adba68b8a5))
* **mcp:** keep page numbers and offsets in the VL-OCR markdown ([#1226](https://github.com/superlinked/sie/issues/1226)) ([98ca405](https://github.com/superlinked/sie/commit/98ca405fdd5b5bbbfd1c184f7a701993d49500c8))
* **mcp:** name sie-mcp in the user agent of its SIE calls ([#1238](https://github.com/superlinked/sie/issues/1238)) ([9d62951](https://github.com/superlinked/sie/commit/9d6295195dea5134084f7996313b2c2aa553f5f0))
* **mcp:** read each Docling text item with its page ([#1227](https://github.com/superlinked/sie/issues/1227)) ([b260dd6](https://github.com/superlinked/sie/commit/b260dd6e0458fb4732a267bfffb5aa60dc11a58e))
* **mcp:** target SIE Serverless when only SIE_API_KEY is set ([#1260](https://github.com/superlinked/sie/issues/1260)) ([e28839b](https://github.com/superlinked/sie/commit/e28839b37d88d08ea92f3e71957b40c4f7308b58))
* **models:** add a 256K H100 profile and a single-image bound to Qwen4-35B-A3B-FP8 ([#1196](https://github.com/superlinked/sie/issues/1196)) ([2d79919](https://github.com/superlinked/sie/commit/2d799192a35df9fb830e976b24753126e715dda1))
* **models:** add an H100 MTP profile to Qwen4-35B-A3B-FP8 ([#1220](https://github.com/superlinked/sie/issues/1220)) ([369a6a1](https://github.com/superlinked/sie/commit/369a6a13aef210be16bc8a68b21e8b9e28906fca))
* **models:** add perplexity-ai/pplx-decider-flash-v1.3 ([#1331](https://github.com/superlinked/sie/issues/1331)) ([e096774](https://github.com/superlinked/sie/commit/e0967740e1fc71d622c072d2833847059b0e897c))
* **models:** declare a grammar profile for Qwen4-35B-A3B-FP8's 256K batch lane ([#1231](https://github.com/superlinked/sie/issues/1231)) ([13ef9ee](https://github.com/superlinked/sie/commit/13ef9ee6e3744d8c6e2d4cc10101f1586aa274dd))
* **sdk:** add last_model_revision to the async client ([#1313](https://github.com/superlinked/sie/issues/1313)) ([842e62a](https://github.com/superlinked/sie/commit/842e62a15c3d31fa4a299413216616e22533ee0f))
* **sdk:** one rule for model loading and resource exhaustion in every retry ladder ([#1319](https://github.com/superlinked/sie/issues/1319)) ([c92c592](https://github.com/superlinked/sie/commit/c92c59242b97b9695707ac90b2c312f627c88758))
* **sdk:** raise SIEConnectionError with redacted messages for every transport failure ([#1317](https://github.com/superlinked/sie/issues/1317)) ([0c7867d](https://github.com/superlinked/sie/commit/0c7867d41df3581f435ce53815c63e2b068fb373))
* **server:** answer /v1/decisions with fine-tuned sequence classifiers ([#1248](https://github.com/superlinked/sie/issues/1248)) ([0e479ae](https://github.com/superlinked/sie/commit/0e479ae73cc852e3f75a88786ce2484f70924ebd))
* **server:** log shard token lengths and /v1/loads when an SGLang embedding POST times out ([#1242](https://github.com/superlinked/sie/issues/1242)) ([1642a32](https://github.com/superlinked/sie/commit/1642a32fce40b29facb6a6aa8455cc90440814cf))
* **server:** serve EmbeddingGemma 2 through the generic transformers text encoder ([#1312](https://github.com/superlinked/sie/issues/1312)) ([7434c80](https://github.com/superlinked/sie/commit/7434c80fe2f343f77c1a53b01aaed13be7f6a1be))
* **server:** serve fixed-head text classifiers through extract ([#1229](https://github.com/superlinked/sie/issues/1229)) ([9de172b](https://github.com/superlinked/sie/commit/9de172bb905a994119bbd30a566436cbb94f5a1a))
* **sidecar:** carry profile adaptive_batching overrides over IPC ([#1200](https://github.com/superlinked/sie/issues/1200)) ([9799bd1](https://github.com/superlinked/sie/commit/9799bd1d4f2bb853f9f3d31b5a000e50348ab7b3))


### Bug Fixes

* **admission:** reserve KV for every generated sequence ([#1221](https://github.com/superlinked/sie/issues/1221)) ([d32b78c](https://github.com/superlinked/sie/commit/d32b78caaf215bb26bb84d5e94d8e0b2f663ff4b))
* bound int() on digit strings from upstream replies, OCR output and extract results ([#1359](https://github.com/superlinked/sie/issues/1359)) ([0d62ae2](https://github.com/superlinked/sie/commit/0d62ae2476d109c1da5235c8ba39e49fff23a562))
* bound the model string repeated in model-not-found messages ([#1250](https://github.com/superlinked/sie/issues/1250)) ([cf10f3c](https://github.com/superlinked/sie/commit/cf10f3c9b9169a9b1539c0944d7c6d588a4fdbf1))
* check TypeScript extract responses and rerank scores as the Python SDK and integrations do ([#1363](https://github.com/superlinked/sie/issues/1363)) ([5f4bf8f](https://github.com/superlinked/sie/commit/5f4bf8fc1c8cde7124b10f09d83893faae20c444))
* **config:** keep stored configs within the gateway YAML parser's limits ([#1318](https://github.com/superlinked/sie/issues/1318)) ([9707c3b](https://github.com/superlinked/sie/commit/9707c3bdffd94cfb8022efde8ce7468b587fc59b))
* **deps:** replace orjson with meteorjson ([#1218](https://github.com/superlinked/sie/issues/1218)) ([636feee](https://github.com/superlinked/sie/commit/636feeed5b6041e8b41dbef677683d20e392be0f))
* **gateway:** answer an input over the context window as OpenAI does ([#1286](https://github.com/superlinked/sie/issues/1286)) ([e18cdfe](https://github.com/superlinked/sie/commit/e18cdfe77a074bb8572b9fa6fd2c1e3ca5109759))
* **gateway:** answer config and pool reads only about models the caller may see ([#1324](https://github.com/superlinked/sie/issues/1324)) ([45633fc](https://github.com/superlinked/sie/commit/45633fc4187a54aa308ef0556b2a92b2b16e161c))
* **gateway:** bound caller names repeated in /v1/messages and /v1/responses refusals ([#1244](https://github.com/superlinked/sie/issues/1244)) ([8521f9b](https://github.com/superlinked/sie/commit/8521f9bde1510d8a39d1c971475b226f565f95be))
* **gateway:** bound the recursion depth of the request-id peek ([#1349](https://github.com/superlinked/sie/issues/1349)) ([859ffbc](https://github.com/superlinked/sie/commit/859ffbcb99e656787b2c71ab6e1be2c3e3376ed5))
* **gateway:** cut every caller value a refusal repeats at 64 characters ([#1321](https://github.com/superlinked/sie/issues/1321)) ([72d7373](https://github.com/superlinked/sie/commit/72d73738821bda80112b76c25b2f5ebac6780c25))
* **gateway:** cut the model name a /v1/moderations refusal repeats at 64 characters ([#1252](https://github.com/superlinked/sie/issues/1252)) ([069608f](https://github.com/superlinked/sie/commit/069608f4dd55885088f675cdc8ccd83bece2b51a))
* **gateway:** cut the model name and bundle override that refusals repeat for unregistered models ([#1323](https://github.com/superlinked/sie/issues/1323)) ([8fa9214](https://github.com/superlinked/sie/commit/8fa92148b5ea62aa10f459052691a06422674dbd))
* **gateway:** cut the parse error text a refused JSON body repeats ([#1327](https://github.com/superlinked/sie/issues/1327)) ([fec9f01](https://github.com/superlinked/sie/commit/fec9f0195938052d8768cb30c7292b74654830a0))
* **gateway:** fail fast on undecodable stream terminals and count result decode failures ([#1341](https://github.com/superlinked/sie/issues/1341)) ([f27c5b6](https://github.com/superlinked/sie/commit/f27c5b686d3f0b6869da530f23d66e44f1a09de5))
* **gateway:** ignore an undecodable result where a decodable one would not be stored ([#1346](https://github.com/superlinked/sie/issues/1346)) ([a9010d3](https://github.com/superlinked/sie/commit/a9010d39a4e02fb668f98f3ca2187961d5e83f8e))
* **gateway:** keep stream republish races from ending the wrong attempt ([#1351](https://github.com/superlinked/sie/issues/1351)) ([0423cca](https://github.com/superlinked/sie/commit/0423cca0063348191d9ad7e84f52fd53bb97e232))
* **gateway:** name only the models the caller may see on the operational routes ([#1326](https://github.com/superlinked/sie/issues/1326)) ([e87be50](https://github.com/superlinked/sie/commit/e87be5037f727520825c095be44d88ea888336de))
* **gateway:** reject a terminal generation chunk after a seq gap ([#1201](https://github.com/superlinked/sie/issues/1201)) ([24efa8b](https://github.com/superlinked/sie/commit/24efa8b45754379d85a357322ca316a6e8927189))
* **gateway:** report a partial moderations result as the failing input, not a gateway fault ([#1224](https://github.com/superlinked/sie/issues/1224)) ([749e5ca](https://github.com/superlinked/sie/commit/749e5cab60893c4171deda59e948e5ff9f4c66a0))
* **gateway:** track an offloaded payload again however its write ends ([#1350](https://github.com/superlinked/sie/issues/1350)) ([433cfb1](https://github.com/superlinked/sie/commit/433cfb137449ec9faf7f18d6bd8abe239e83643c))
* **gateway:** type streamed worker errors from the buffered table ([#1267](https://github.com/superlinked/sie/issues/1267)) ([6d7a05e](https://github.com/superlinked/sie/commit/6d7a05e9be600b6805a8e2a39bff40abb10085d8))
* **gateway:** wait for a stream leader within the request's retry budget ([#1342](https://github.com/superlinked/sie/issues/1342)) ([ee2ffc4](https://github.com/superlinked/sie/commit/ee2ffc48c8c256a3e83131664336891487ecc1b3))
* **integrations:** never invent a score for an unscored rerank input ([#1365](https://github.com/superlinked/sie/issues/1365)) ([408cc7c](https://github.com/superlinked/sie/commit/408cc7c3956e04c8aa9fe4c9f2e8ac2301e0fafd))
* **integrations:** type-check reply scores and LanceDB entity offsets and boxes ([#1360](https://github.com/superlinked/sie/issues/1360)) ([bc0f8cc](https://github.com/superlinked/sie/commit/bc0f8cc6c327c6b2948043c046b94000e84eec2b))
* **kokoro:** phonemize long runs without spaces in linear time ([#1187](https://github.com/superlinked/sie/issues/1187)) ([e006ce4](https://github.com/superlinked/sie/commit/e006ce404cb40e4c12e11af9ea8d041e8da4189b))
* **lancedb-ts:** rerank hybrid results by SIE score and keep column types ([#1366](https://github.com/superlinked/sie/issues/1366)) ([0b03e06](https://github.com/superlinked/sie/commit/0b03e0604205adafdba4c2ab0cdc1fcf387ae0be))
* **mcp:** serve an anonymous edge without allowed hosts to this machine only ([#1251](https://github.com/superlinked/sie/issues/1251)) ([471966d](https://github.com/superlinked/sie/commit/471966d6fe76c4a7278b2c83c960bea84e23c14d))
* **mcp:** treat blank model and base URL env vars as unset ([#1152](https://github.com/superlinked/sie/issues/1152)) ([468bf25](https://github.com/superlinked/sie/commit/468bf250ba8abd265bebf425b730d6fcc7b552a7))
* **messages:** accept anthropic-version 2026-10-21 on /v1/messages ([#1216](https://github.com/superlinked/sie/issues/1216)) ([dbf3f3a](https://github.com/superlinked/sie/commit/dbf3f3abb42c73828fc455647ab3ebdc8b1e4c8f))
* **openapi:** document extract objects, integer boxes and typed gateway classifications ([#1364](https://github.com/superlinked/sie/issues/1364)) ([61b7e46](https://github.com/superlinked/sie/commit/61b7e468b50978b6dbd56a274f635ac399d4bedf))
* **release:** pass image matrix values to the GHCR publisher through env ([#1206](https://github.com/superlinked/sie/issues/1206)) ([f626e98](https://github.com/superlinked/sie/commit/f626e98a065706d08d30f3375ac76fedb200b953))
* **release:** pin the chart's source and refuse OCI image annotations ([#1209](https://github.com/superlinked/sie/issues/1209)) ([48712c6](https://github.com/superlinked/sie/commit/48712c69945b5226da8c2816dbbb916896cd064e))
* **release:** refuse a chart that declares another name or version ([#1208](https://github.com/superlinked/sie/issues/1208)) ([80a6078](https://github.com/superlinked/sie/commit/80a6078b8a709b2ed64da413c6c7269f1b49e4a0))
* **sdk:** declare the WorkResult fields the worker writes, with their wire types ([#1352](https://github.com/superlinked/sie/issues/1352)) ([a3f5fb1](https://github.com/superlinked/sie/commit/a3f5fb1ffd40e51ec3c93f8a0f599613ee07ce00))
* **sdk:** follow a 303 continuation under a base URL with userinfo ([#1343](https://github.com/superlinked/sie/issues/1343)) ([b8458d5](https://github.com/superlinked/sie/commit/b8458d578973f3ab07137751a32f58b666bcfac8))
* **sdk:** give an accepted result one read timeout from its first redirect ([#1325](https://github.com/superlinked/sie/issues/1325)) ([5144eb6](https://github.com/superlinked/sie/commit/5144eb6c521d936e28e75fe012333070bc818f8f))
* **sdk:** harden async pool creation and deletion, and clean server text in errors ([#1345](https://github.com/superlinked/sie/issues/1345)) ([70b4f1b](https://github.com/superlinked/sie/commit/70b4f1b8aeaae4873fb4cda5f90a635504636aae))
* **sdk:** have async delete_pool act only on its own creation, and stop when cancelled ([#1354](https://github.com/superlinked/sie/issues/1354)) ([7525914](https://github.com/superlinked/sie/commit/7525914f4562b0eec4289c873aa93d5a1a9696a3))
* **sdk:** keep a base URL path in both clients and keep credentialed requests under it ([#1330](https://github.com/superlinked/sie/issues/1330)) ([03d275c](https://github.com/superlinked/sie/commit/03d275cb34f5bb4d33e9f6ce33da8c4c113f9ad7))
* **sdk:** keep base URL userinfo out of request and WebSocket URLs, and refuse refs that cannot be sent ([#1353](https://github.com/superlinked/sie/issues/1353)) ([e26ab7b](https://github.com/superlinked/sie/commit/e26ab7be8b4d7d9da9c167087bedbfe2199e2a29))
* **sdk:** keep caught error text and control characters out of TypeScript errors and storage logs ([#1294](https://github.com/superlinked/sie/issues/1294)) ([75a2c2a](https://github.com/superlinked/sie/commit/75a2c2a0517dae6d40649faa4cf3882ec0c0d99b))
* **sdk:** keep the final attempt's waits and reads inside its bound ([#1328](https://github.com/superlinked/sie/issues/1328)) ([975ea88](https://github.com/superlinked/sie/commit/975ea884995d10c33cd1c442d8ae103a4f592c11))
* **sdk:** never send a generation again once it came back through a continuation ([#1322](https://github.com/superlinked/sie/issues/1322)) ([cbdad5e](https://github.com/superlinked/sie/commit/cbdad5ec312d678c493457ef5e3f5a31f2c5179e))
* **sdk:** omit a meter header too long to convert ([#1358](https://github.com/superlinked/sie/issues/1358)) ([b77fa6f](https://github.com/superlinked/sie/commit/b77fa6fd1459086f8881bcd5f2971cc9aed5ad8a))
* **sdk:** raise SDK errors for replies and messages that cannot be decoded, without the body in the chain ([#1356](https://github.com/superlinked/sie/issues/1356)) ([f478cff](https://github.com/superlinked/sie/commit/f478cffdd195a6b77b3fa19738b0f482d6048a22))
* **sdk:** refuse a base URL with a dot segment ([#1344](https://github.com/superlinked/sie/issues/1344)) ([9581d8b](https://github.com/superlinked/sie/commit/9581d8bcec5dcc8d7b5972c3cfabae706692ab0b))
* **sdk:** refuse every caller value a transport cannot send as a header ([#1357](https://github.com/superlinked/sie/issues/1357)) ([cf584a3](https://github.com/superlinked/sie/commit/cf584a338ed4a37e4fc09f2416333439857c9b11))
* **sdk:** remove control characters from error codes, params and other labels ([#1355](https://github.com/superlinked/sie/issues/1355)) ([d926e34](https://github.com/superlinked/sie/commit/d926e34be6daf0d29405c899906ef03dbd750ec7))
* **sdk:** wait past the server's redirect point by default ([#1335](https://github.com/superlinked/sie/issues/1335)) ([3fed110](https://github.com/superlinked/sie/commit/3fed110c7ae657f892bf90cf795d5e2739d8b186))
* send scores on queued extract results and raise RequestError for malformed extract responses ([#1361](https://github.com/superlinked/sie/issues/1361)) ([bdcc508](https://github.com/superlinked/sie/commit/bdcc50894959e9ae415dca4ccfd8032a4843bb37))
* **server:** bound the unknown field name repeated in chat, completions and rerank refusals ([#1249](https://github.com/superlinked/sie/issues/1249)) ([aa710b1](https://github.com/superlinked/sie/commit/aa710b163af595e7150fe62eb4166e894c5e36d1))
* **server:** hold the cross-encoder LoRA runtime to its declared revision pins ([#1300](https://github.com/superlinked/sie/issues/1300)) ([811622b](https://github.com/superlinked/sie/commit/811622bd4fd3622d79127a3206d76f187a6bde0b))
* **server:** hold the SGLang and label-token LoRA runtimes to their declared pins and fetched sources ([#1304](https://github.com/superlinked/sie/issues/1304)) ([e97037e](https://github.com/superlinked/sie/commit/e97037e293be785bd882926558c4acfb15c5803d))
* **server:** honor offline policy in Sentence Transformers module loading ([#1197](https://github.com/superlinked/sie/issues/1197)) ([75bd43e](https://github.com/superlinked/sie/commit/75bd43e28016aef0ddebf824eb169323820de5ae))
* **server:** keep labels outside a segment in the softmax when the model has none_label ([#1198](https://github.com/superlinked/sie/issues/1198)) ([a32d5cb](https://github.com/superlinked/sie/commit/a32d5cba0a7dd401aaaa4f6a5556ac8323334791))
* **server:** load PEFT-mixin LoRAs only from the directory fetch_lora validated ([#1307](https://github.com/superlinked/sie/issues/1307)) ([f2e0feb](https://github.com/superlinked/sie/commit/f2e0feb1ecfe08a8c2df9f01f24091c27352da66))
* **server:** pin local checkpoints and confirm scoring-config absence offline ([#1204](https://github.com/superlinked/sie/issues/1204)) ([12878a4](https://github.com/superlinked/sie/commit/12878a46a06c8b360784bc8d03154b88ad0d3511))
* **server:** pool the first real token for CLS on a left-padded PyTorchEmbeddingAdapter batch ([#1311](https://github.com/superlinked/sie/issues/1311)) ([c8b6b85](https://github.com/superlinked/sie/commit/c8b6b85009b556887e5fc29514c45be9ce584aa3))
* **server:** publish a derived serving artifact on macOS ([#1253](https://github.com/superlinked/sie/issues/1253)) ([47ad377](https://github.com/superlinked/sie/commit/47ad3777cc63fb0e2cb5d9b7ab238f209ec04150))
* **server:** return pixel [x, y, w, h] boxes for Florence-2 OCR with region ([#1362](https://github.com/superlinked/sie/issues/1362)) ([b7b0edb](https://github.com/superlinked/sie/commit/b7b0edb5e5b658324ddb1e62ece81053f01b4c9d))
* **server:** score a causal reranker on CPU as on CUDA ([#1258](https://github.com/superlinked/sie/issues/1258)) ([dd0698c](https://github.com/superlinked/sie/commit/dd0698c2c17df2174527b405823bf86eb55bd605))
* **server:** start no remote request after a failure in the same batch ([#1235](https://github.com/superlinked/sie/issues/1235)) ([8b11663](https://github.com/superlinked/sie/commit/8b11663f4e21ea2acecadcf853c7056d3aa5dfc0))
* **ts-sdk:** recover native score request token counts ([#1109](https://github.com/superlinked/sie/issues/1109)) ([c333f85](https://github.com/superlinked/sie/commit/c333f85e040c10230d1e19a0c1234460ae6d75be))
* **wire:** one output_dtype value set on every encode surface ([#1290](https://github.com/superlinked/sie/issues/1290)) ([6ae649b](https://github.com/superlinked/sie/commit/6ae649be3969069aae593679d8075e87aeb7a9bf))
* **wire:** read unit counts and terminal usage by field name only ([#1337](https://github.com/superlinked/sie/issues/1337)) ([97ec612](https://github.com/superlinked/sie/commit/97ec61263ab4c76647e333989920e652c821e437))


### Performance Improvements

* **server:** encode IPC responses with one msgspec encoder ([#1199](https://github.com/superlinked/sie/issues/1199)) ([0e37ab9](https://github.com/superlinked/sie/commit/0e37ab93599784214777e81c1731f303c67b136e))
* **server:** group pre-formed batches before the adapter lock ([#1202](https://github.com/superlinked/sie/issues/1202)) ([10e115c](https://github.com/superlinked/sie/commit/10e115c1b4ac12c52ce1052b475eacf340c875aa))
* **server:** reuse one pooled HTTP client for the chat proxy to the generation child ([#1177](https://github.com/superlinked/sie/issues/1177)) ([e0613b1](https://github.com/superlinked/sie/commit/e0613b10da6c0df68bca7d93b9b0206ff5f665e5))
* **server:** shorten the first load of the label-token engine ([#1192](https://github.com/superlinked/sie/issues/1192)) ([ed0240d](https://github.com/superlinked/sie/commit/ed0240dfeb9cb7d0a09615cb367f89acd4e5ce03))
* **sidecar:** cache EnsureModelReady Ready answers in the dispatcher ([#1203](https://github.com/superlinked/sie/issues/1203)) ([20b79fe](https://github.com/superlinked/sie/commit/20b79fefb85f898b07587f89c67d3265198a6ec5))

## [0.12.0](https://github.com/superlinked/sie/compare/v0.11.7...v0.12.0) (2026-12-09)


### ⚠ BREAKING CHANGES

* **sdk:** the SDKs no longer have `client.connections`, `client.jobs.execute`, `client.jobs.repair`, the connector arguments of `client.jobs.submit`, the `control_plane_url`/`controlPlaneUrl` and `org` client options, or the connector and connection types and helpers. Pass inline items to `client.jobs.submit` and write what `client.jobs.results` returns to your own store. COMPATIBILITY.md lists what was removed.

### Features

* **helm:** let worker sidecars use their own gateway token ([#1185](https://github.com/superlinked/sie/issues/1185)) ([46393b9](https://github.com/superlinked/sie/commit/46393b92d835d8e1e2acceda32f49fa8f6936897))
* **sdk:** remove connector jobs and connections ([#1167](https://github.com/superlinked/sie/issues/1167)) ([51b1df4](https://github.com/superlinked/sie/commit/51b1df431ddfcc34923c2790686f84a88bbaba06))
* **server:** preload LoRAs on the in-process label-token adapter ([#1181](https://github.com/superlinked/sie/issues/1181)) ([6cf2107](https://github.com/superlinked/sie/commit/6cf2107a5ba722b900d31dc225d18620e15707b9))


### Bug Fixes

* answer requests sooner after a NATS server vanishes ([#1193](https://github.com/superlinked/sie/issues/1193)) ([143789b](https://github.com/superlinked/sie/commit/143789bd730bb51cec265f88b3810f913aa4337b))
* **gateway:** resend work that a lost NATS server did not acknowledge ([#1186](https://github.com/superlinked/sie/issues/1186)) ([1787a0e](https://github.com/superlinked/sie/commit/1787a0e80ba7abac53b3654b880df00f9ad10be2))
* **helm:** keep the created Hugging Face token apart from other credentials ([#1188](https://github.com/superlinked/sie/issues/1188)) ([b058a5d](https://github.com/superlinked/sie/commit/b058a5df108b705f3ae288188640a171fcb5bd9c))
* **helm:** keep the release record under the Secret size limit ([#1172](https://github.com/superlinked/sie/issues/1172)) ([b99bb9a](https://github.com/superlinked/sie/commit/b99bb9a8a317ca844060ce8ac4a49605e7fab0a6))
* **helm:** make the config store writable and spread NATS across nodes ([#1173](https://github.com/superlinked/sie/issues/1173)) ([9325eb0](https://github.com/superlinked/sie/commit/9325eb03e288b8c93270c218e32d8a33896bb311))
* **helm:** offer the transformers5 lane on AWS and drop Loki's memcached ([#1180](https://github.com/superlinked/sie/issues/1180)) ([a386163](https://github.com/superlinked/sie/commit/a3861633c47df93e88f1c6958bb0448f4934f925))
* **helm:** spread gateways across zones and document rollouts behind an NLB ([#1195](https://github.com/superlinked/sie/issues/1195)) ([69549bd](https://github.com/superlinked/sie/commit/69549bd32d1071e4921afde383165570b4e47654))
* **release:** retry interrupted image pushes and incomplete artifact downloads ([#1169](https://github.com/superlinked/sie/issues/1169)) ([c10d691](https://github.com/superlinked/sie/commit/c10d691abe6b2ae289c0e0932030b78107288976))
* replace a NATS connection to a vanished server within seconds ([#1174](https://github.com/superlinked/sie/issues/1174)) ([00c6c89](https://github.com/superlinked/sie/commit/00c6c89ae3578296d6b729447f5257bfcd9316ae))
* **sdk:** refuse job result refs that are not http(s) URLs ([#1171](https://github.com/superlinked/sie/issues/1171)) ([fbaa853](https://github.com/superlinked/sie/commit/fbaa8530feb0540b8046d5bf5e23c1a3a48733e3))
* **server-sidecar:** avoid work refusals during config epoch takeover ([#1178](https://github.com/superlinked/sie/issues/1178)) ([f3685c9](https://github.com/superlinked/sie/commit/f3685c9e81e7023421fdeeb31e1dc8c2eb76cadb))
* **server-sidecar:** restore configs to a restarted worker process ([#1176](https://github.com/superlinked/sie/issues/1176)) ([e0938f1](https://github.com/superlinked/sie/commit/e0938f1c932d6212d61894463d000b6d58f41892))
* **server:** keep GPU random draws apart from CUDA graph recording ([#1168](https://github.com/superlinked/sie/issues/1168)) ([58bd2d4](https://github.com/superlinked/sie/commit/58bd2d40c2a5a358365b01dcd390749f9f3e81d2))
* **server:** keep label-token scores independent of batch size ([#1189](https://github.com/superlinked/sie/issues/1189)) ([e79115c](https://github.com/superlinked/sie/commit/e79115c84b51d877fc42b69b838daf1dfad7c3b6))
* **server:** let decision adapters default an unset max_sequence_length ([#1175](https://github.com/superlinked/sie/issues/1175)) ([2fba0b0](https://github.com/superlinked/sie/commit/2fba0b0eff6b37a600574f651d413b946f02346a))
* **server:** read label-token weights before copying them to the GPU ([#1182](https://github.com/superlinked/sie/issues/1182)) ([9d2dc92](https://github.com/superlinked/sie/commit/9d2dc92be4770cc701c0bc954c869fdca21a1c80))


### Performance Improvements

* **server:** keep in-process Triton kernels and tuning results across restarts ([#1184](https://github.com/superlinked/sie/issues/1184)) ([507a3d8](https://github.com/superlinked/sie/commit/507a3d83349ff36962df16b3460781d580b055ce))

## [0.11.7](https://github.com/superlinked/sie/compare/v0.11.6...v0.11.7) (2026-12-07)


### Features

* **config:** let a model alias select one of its target's LoRA adapters ([#1165](https://github.com/superlinked/sie/issues/1165)) ([a57c927](https://github.com/superlinked/sie/commit/a57c927ec347fbd1f258ec510c702e62be0c07b2))
* **config:** publish a model version and roll it back through runtime aliases ([#1120](https://github.com/superlinked/sie/issues/1120)) ([ab0975c](https://github.com/superlinked/sie/commit/ab0975c0a226f1c41830e45ce585d4bda96cf163))
* **decisions:** active labels per label-token LoRA slot and exclusive classification ([#1154](https://github.com/superlinked/sie/issues/1154)) ([8f15433](https://github.com/superlinked/sie/commit/8f1543301bfdb8f3cdae7a25fe0f4b81fd52c1d8))
* **decisions:** in-process Qwen3.5 label-token adapter with mixed LoRA slots ([#1142](https://github.com/superlinked/sie/issues/1142)) ([f5a41e8](https://github.com/superlinked/sie/commit/f5a41e8cc6733a295b9b4fa6cafa4886fa350190))
* **decisions:** one-pass label-token decision adapter on the SGLang lane ([#1122](https://github.com/superlinked/sie/issues/1122)) ([49bb710](https://github.com/superlinked/sie/commit/49bb71021e12bcd666aa2a607531dee1de7d5229))
* **decisions:** segments, batched inputs and a version id for fixed-question models ([#1123](https://github.com/superlinked/sie/issues/1123)) ([755ae4f](https://github.com/superlinked/sie/commit/755ae4f18b8157f97fbbd5eb855a2c168613d5cd))
* **decisions:** select a LoRA per request on the SGLang decision lane ([#1124](https://github.com/superlinked/sie/issues/1124)) ([f3a2f52](https://github.com/superlinked/sie/commit/f3a2f521f079c11bfca4f6483b0cb156dd8d9f42))
* **decisions:** version, calibration and segments per LoRA slot in the in-process label-token adapter ([#1159](https://github.com/superlinked/sie/issues/1159)) ([70f3f73](https://github.com/superlinked/sie/commit/70f3f73db7623db53e17a5f563e951120fdc27cd))
* **gateway,server:** add OpenAI-compatible POST /v1/audio/speech ([#1102](https://github.com/superlinked/sie/issues/1102)) ([3fe6a67](https://github.com/superlinked/sie/commit/3fe6a672b8478f72526c6638a32e325ab974b6a9))
* **helm:** add AWS l40s and rtx-pro-6000 machine profiles ([#1118](https://github.com/superlinked/sie/issues/1118)) ([8fd37b3](https://github.com/superlinked/sie/commit/8fd37b3494a2acefcb2ecf051aa834371a3559cf))
* **models:** add hyper3labs/hyper3-embed-deu on a transformers 5 dense adapter ([#1158](https://github.com/superlinked/sie/issues/1158)) ([2952ed7](https://github.com/superlinked/sie/commit/2952ed708312b218413bfe50701d90311234ccf8))
* **server,sidecar:** mix LoRAs in one batch for adapters that select LoRA per request ([#1121](https://github.com/superlinked/sie/issues/1121)) ([aa1153b](https://github.com/superlinked/sie/commit/aa1153b3e51e454d18ce9b34be5f2be4cdd3ecf5))
* **server:** add Qwen4-35B-A3B-FP8 generation config and qwen4 reasoning format ([#1157](https://github.com/superlinked/sie/issues/1157)) ([cb52a2e](https://github.com/superlinked/sie/commit/cb52a2ea91f72fb03a7104a32fe831f4d3a41084))
* **server:** move the sglang-cu130 bundle to SGLang 1.0.0 ([#1125](https://github.com/superlinked/sie/issues/1125)) ([2742710](https://github.com/superlinked/sie/commit/2742710e723a12b48813643fdee0616dda5eb560))


### Bug Fixes

* **decisions:** keep a shared mixed-LoRA call within one forward's limits ([#1140](https://github.com/superlinked/sie/issues/1140)) ([c281a4d](https://github.com/superlinked/sie/commit/c281a4d5b75f3c51d29e24cc91b8f9b207e149ca))
* **deps:** bump serde_json to 1.0.157 ([#1160](https://github.com/superlinked/sie/issues/1160)) ([20c0022](https://github.com/superlinked/sie/commit/20c002200407d063fff313398f1a3ca153099e21))
* **deps:** bump yanked pin-project-lite to 0.2.19 ([#1106](https://github.com/superlinked/sie/issues/1106)) ([f253220](https://github.com/superlinked/sie/commit/f25322056ef1f9959c61f0a40c00352af87dd938))
* **gateway:** pass the worker's Retry-After hint through for LORA_LOADING ([#1146](https://github.com/superlinked/sie/issues/1146)) ([57d72d7](https://github.com/superlinked/sie/commit/57d72d7ce6093c8e13d932898ccc7dab325807be))
* **images:** pin sie-config and sie-mcp dependencies to uv.lock ([#1129](https://github.com/superlinked/sie/issues/1129)) ([ca8bfc5](https://github.com/superlinked/sie/commit/ca8bfc51d57bd13fc61f46533e02f6c6e19f187a))
* **images:** pin the sie-server venv OpenTelemetry packages to uv.lock ([#1130](https://github.com/superlinked/sie/issues/1130)) ([fe12de7](https://github.com/superlinked/sie/commit/fe12de7b48fea676abb0873fc1cadac5ceb92e87))
* **kokoro:** refuse unreadable and unspeakable text per item ([#1156](https://github.com/superlinked/sie/issues/1156)) ([fb5ef8e](https://github.com/superlinked/sie/commit/fb5ef8e1642b7067f80acc4b629a16b0539ba049))
* **server:** fail a load at once when SGLang refuses a startup LoRA ([#1128](https://github.com/superlinked/sie/issues/1128)) ([ba97549](https://github.com/superlinked/sie/commit/ba97549d3648eb0cb71d717a025a2da3ef8e47e3))
* **sidecar:** let local-ingest batches run as long as their caller waits ([#1166](https://github.com/superlinked/sie/issues/1166)) ([2cae32b](https://github.com/superlinked/sie/commit/2cae32b8a113288205f96772c37ee35c38c6cca4))


### Performance Improvements

* **decisions:** answer a mixed-LoRA batch in one engine call ([#1138](https://github.com/superlinked/sie/issues/1138)) ([ac076a8](https://github.com/superlinked/sie/commit/ac076a836801f9b8101a9f7abd691fd6e50bb3a6))
* **decisions:** label-token warm-up ends with overlapping engine calls of varied row lengths ([#1147](https://github.com/superlinked/sie/issues/1147)) ([200225d](https://github.com/superlinked/sie/commit/200225da974dec7254fa27733823d2f7f628e946))
* **decisions:** tokenize decision items once, through the fast tokenizer backend ([#1141](https://github.com/superlinked/sie/issues/1141)) ([7967686](https://github.com/superlinked/sie/commit/7967686e530f48aa2710c299ce4c843364d376ff))
* **kokoro:** skip cuDNN autotuning in Kokoro's convolutions ([#1105](https://github.com/superlinked/sie/issues/1105)) ([6f27353](https://github.com/superlinked/sie/commit/6f273530817fb15355f60703a2929d55a1ee8d3f))
* **kokoro:** warm up the adapter at load time ([#1107](https://github.com/superlinked/sie/issues/1107)) ([f276b49](https://github.com/superlinked/sie/commit/f276b495243b05f22f2b95a21719400fd47cdfd3))
* **server,sidecar:** keep the serving heap out of full GC and let label-token items share engine calls ([#1127](https://github.com/superlinked/sie/issues/1127)) ([8035316](https://github.com/superlinked/sie/commit/8035316e4951a700fe48f5c3f8d0d60245bc8ec2))
* **sidecar:** admit the batches in flight and the next one by default ([#1132](https://github.com/superlinked/sie/issues/1132)) ([b954a02](https://github.com/superlinked/sie/commit/b954a021f623c7d075340b64ba5c7dce963de395))
* **sidecar:** do not hold batches open for an engine-batched backend ([#1133](https://github.com/superlinked/sie/issues/1133)) ([b456056](https://github.com/superlinked/sie/commit/b4560561b2963a636221b9cf44fa8056c879225a))
* **sidecar:** raise the default batch item cap from 12 to 32 ([#1144](https://github.com/superlinked/sie/issues/1144)) ([db85a20](https://github.com/superlinked/sie/commit/db85a208c5c66081a2972c07faaaae45d27eef79))
* **sidecar:** widen pull-loop admission for engine-batched backends ([#1131](https://github.com/superlinked/sie/issues/1131)) ([1e6e77d](https://github.com/superlinked/sie/commit/1e6e77d005c14c3a5d7cd7f70feaf36517969975))

## [0.11.6](https://github.com/superlinked/sie/compare/v0.11.5...v0.11.6) (2026-12-02)


### Features

* **models:** add fastino/gliner2.5-multi-v1 ([#1027](https://github.com/superlinked/sie/issues/1027)) ([5141374](https://github.com/superlinked/sie/commit/5141374dd55c5259c4aecc9386e9cfa4cc81ef89))
* **models:** add perplexity-ai/pplx-decider-v1.3 ([#1026](https://github.com/superlinked/sie/issues/1026)) ([22bea94](https://github.com/superlinked/sie/commit/22bea94b731ed8e34e982a148798931ace5c89da))
* **server:** restore declared tokenizer dependencies through the model cache ([#1099](https://github.com/superlinked/sie/issues/1099)) ([f4cffc1](https://github.com/superlinked/sie/commit/f4cffc10b52e283873fd030cc289791b4decf608))


### Bug Fixes

* **sdk:** keep the response model on async encode and extract results ([#1067](https://github.com/superlinked/sie/issues/1067)) ([d16df39](https://github.com/superlinked/sie/commit/d16df39cf4bfe520ea7e0399166cf5721fc206ae))
* **server:** let a model override the Hub download ignore list ([#1098](https://github.com/superlinked/sie/issues/1098)) ([321c60b](https://github.com/superlinked/sie/commit/321c60b3049978a152e00d12e8a2ce39b20780d3))

## [0.11.5](https://github.com/superlinked/sie/compare/v0.11.4...v0.11.5) (2026-12-01)


### Features

* **api:** report completion_tokens_details.reasoning_tokens on chat usage ([#1084](https://github.com/superlinked/sie/issues/1084)) ([3a079ef](https://github.com/superlinked/sie/commit/3a079ef7c410117f857da97c3f3228ab89230c4b))
* **helm:** let a worker lane override the sidecar batcher settings ([#1045](https://github.com/superlinked/sie/issues/1045)) ([15e0ea3](https://github.com/superlinked/sie/commit/15e0ea310fe2633160deae57fda454ccbae217e5))
* **server:** forward SGLang engine output to the server log ([#1071](https://github.com/superlinked/sie/issues/1071)) ([4177a8a](https://github.com/superlinked/sie/commit/4177a8a24590df05fdd0ba6a4f940f1427adfacf))
* **server:** load the Kokoro letter-to-sound model from a data wheel in the default bundle ([#1068](https://github.com/superlinked/sie/issues/1068)) ([67e439e](https://github.com/superlinked/sie/commit/67e439e395ee7ed7d56bb4f13fe2bf49f9762734))
* **streaming:** keep idle chat streams alive with SSE comments ([#1083](https://github.com/superlinked/sie/issues/1083)) ([1653443](https://github.com/superlinked/sie/commit/1653443b0b2fb8b63eb9f7cb6d4951f7a2644d0f))


### Bug Fixes

* **examples:** make wine-recommender requirements installable ([#1088](https://github.com/superlinked/sie/issues/1088)) ([269b5f5](https://github.com/superlinked/sie/commit/269b5f5474075a0501e0fc26f20b904ea79749c5))
* **gateway,server:** answer a reached upstream rate or concurrency cap with 429 ([#1077](https://github.com/superlinked/sie/issues/1077)) ([8866a79](https://github.com/superlinked/sie/commit/8866a799cad19eb000cfd2e0ae718017dabd8dd2))
* **gateway:** give every error answer an X-SIE-Request-Id ([#1072](https://github.com/superlinked/sie/issues/1072)) ([bb6867a](https://github.com/superlinked/sie/commit/bb6867a7d8e42b34e9471cbd9b3efd0eb64a87a2))
* **gateway:** keep the retryable refusal code in /v1/embeddings error bodies ([#1073](https://github.com/superlinked/sie/issues/1073)) ([480029b](https://github.com/superlinked/sie/commit/480029b2292bdf8756061e26982d766423612732))
* **server:** apply chat stop to the visible answer and withhold tools for tool_choice none ([#1076](https://github.com/superlinked/sie/issues/1076)) ([fdefefe](https://github.com/superlinked/sie/commit/fdefefe203a0998d47952285f1d60678d1fd8c2c))
* **server:** declare the Kokoro-82M runtime packages in the server manifest ([#1066](https://github.com/superlinked/sie/issues/1066)) ([1fc5e3f](https://github.com/superlinked/sie/commit/1fc5e3f7e86efd77ab73809da2ba24f554c191e6))
* **server:** fail the SGLang generation load when the engine exits during warm-up ([#1075](https://github.com/superlinked/sie/issues/1075)) ([890dd44](https://github.com/superlinked/sie/commit/890dd44abb19fe9dd520297ef2702c9eaf8b3538))
* **server:** keep ColQwen2 document outputs positional and one per item ([#1086](https://github.com/superlinked/sie/issues/1086)) ([8dab11c](https://github.com/superlinked/sie/commit/8dab11cc3eec40336c9dc7ac55093c6a248846ab)), closes [#1085](https://github.com/superlinked/sie/issues/1085)
* **server:** refuse non-streaming chat logprobs that a reasoning upstream answer cannot carry ([#1080](https://github.com/superlinked/sie/issues/1080)) ([4a41fd4](https://github.com/superlinked/sie/commit/4a41fd4082d6b7453a2129666bd54c21317d1c16))
* **server:** report upstream cached prompt tokens on locally counted chat usage ([#1074](https://github.com/superlinked/sie/issues/1074)) ([6e620ba](https://github.com/superlinked/sie/commit/6e620ba657d4a8be2645bd035b59645aca166b06))
* **server:** retry an SGLang embedding POST the engine dropped before responding ([#1094](https://github.com/superlinked/sie/issues/1094)) ([b15fa0f](https://github.com/superlinked/sie/commit/b15fa0fc4548b893c90ac0d35466f03556930ccd))
* **server:** tag GLiClass few-shot examples from the first example token ([#1070](https://github.com/superlinked/sie/issues/1070)) ([ccbf3ac](https://github.com/superlinked/sie/commit/ccbf3acfd31541a52b2bb4305330baf8148ee3f8))
* **server:** warm the SGLang embedding route before the model reports ready ([#1069](https://github.com/superlinked/sie/issues/1069)) ([83fedea](https://github.com/superlinked/sie/commit/83fedea4a7060fb8aec9c1977c6d7690503e20ed))


### Performance Improvements

* **server:** compute MUVERA on the model device in the ColPali, ColQwen and ColSmol adapters ([#1081](https://github.com/superlinked/sie/issues/1081)) ([0ec75c0](https://github.com/superlinked/sie/commit/0ec75c0b345582ae1011a08741bb8a023e856f68)), closes [#443](https://github.com/superlinked/sie/issues/443)
* **server:** compute MUVERA on the model device in the text ColBERT adapters ([#1082](https://github.com/superlinked/sie/issues/1082)) ([bff28ef](https://github.com/superlinked/sie/commit/bff28ef35f9f2bf2adc6a8ed1c09f9d3114ed82a))

## [0.11.4](https://github.com/superlinked/sie/compare/v0.11.3...v0.11.4) (2026-11-30)


### Features

* **server:** add an RTX PRO 6000 32K thinking-bounded profile for recursive-language-model calls on Qwen3.8-27B-FP8 ([#949](https://github.com/superlinked/sie/issues/949)) ([3eb6ef1](https://github.com/superlinked/sie/commit/3eb6ef1397624e9b27e2b6ca61a42b186584d9ae))
* **server:** read Kokoro-82M out-of-lexicon words with a letter-to-sound model ([#1063](https://github.com/superlinked/sie/issues/1063)) ([7e48ef2](https://github.com/superlinked/sie/commit/7e48ef2f054ba2d7a9e49de2b91b2fc2979bd5eb))
* **server:** refuse more choices than an OpenAI upstream's max_choices ([#1041](https://github.com/superlinked/sie/issues/1041)) ([938f8b5](https://github.com/superlinked/sie/commit/938f8b5f38ae7d891b1e569fcaf6caeb6403f743))
* **server:** serve Kokoro-82M text-to-speech through extract ([#1060](https://github.com/superlinked/sie/issues/1060)) ([a2a3874](https://github.com/superlinked/sie/commit/a2a3874730795ea1fc3d4a8b79fada9c609f1350))


### Bug Fixes

* **adapters:** accept cache-owned shared blobs in the LoRA resolver ([#1022](https://github.com/superlinked/sie/issues/1022)) ([5401b69](https://github.com/superlinked/sie/commit/5401b69115aedb3e905c9b55777705433a07f44a)), closes [#1001](https://github.com/superlinked/sie/issues/1001)
* **gateway:** answer unknown paths and wrong methods with JSON errors ([#1061](https://github.com/superlinked/sie/issues/1061)) ([1acdbc9](https://github.com/superlinked/sie/commit/1acdbc955e1137b9e4cc9fc727205fac5ed934de))
* **helm:** schedule dcgm-exporter on GPU nodes outside GKE ([#810](https://github.com/superlinked/sie/issues/810)) ([0e6d746](https://github.com/superlinked/sie/commit/0e6d746c8aa3fb8415c4d415979a66014ffe546f))
* keep encoded, unbounded and failing error answers intact in the OpenAI envelope layers ([#1031](https://github.com/superlinked/sie/issues/1031)) ([112d8f2](https://github.com/superlinked/sie/commit/112d8f2410dc51d756c084c2dc3651de5ab959c5))
* **mcp:** make sie-mcp work against SIE Serverless and redact every copy of a PII value ([#936](https://github.com/superlinked/sie/issues/936)) ([3edbb33](https://github.com/superlinked/sie/commit/3edbb337b70c71ec7081cc4eebc51cfe67c564d6))
* **mcp:** summarize documents through chat completions ([#1037](https://github.com/superlinked/sie/issues/1037)) ([93fe32b](https://github.com/superlinked/sie/commit/93fe32bc1bfdfa50aa3840a760dc59c7b53ee9c2))
* **models:** remove the bge-m3 banking profile, whose LoRA has no effect ([#948](https://github.com/superlinked/sie/issues/948)) ([96684b0](https://github.com/superlinked/sie/commit/96684b023bf0b2aed30bb37e6309932073d8e5af))
* **sdk:** refuse non-uint8 image arrays instead of sending a black or white JPEG ([#876](https://github.com/superlinked/sie/issues/876)) ([732f186](https://github.com/superlinked/sie/commit/732f186e058b8d231dcfce70e553a1d8c205b348))
* **sdk:** reject unresolved routes when selecting a bundle ([#1052](https://github.com/superlinked/sie/issues/1052)) ([510833f](https://github.com/superlinked/sie/commit/510833f887726b84060ff70bcc01991fcd37111c))
* **sdk:** retry 503 LORA_LOADING on score and extract, like encode ([#883](https://github.com/superlinked/sie/issues/883)) ([e4f23cf](https://github.com/superlinked/sie/commit/e4f23cf8169b26417c55d046d073dcc62d907b71))
* **server:** bound GLiClass queue waits with cost-weighted batch progress ([#1057](https://github.com/superlinked/sie/issues/1057)) ([cf04e32](https://github.com/superlinked/sie/commit/cf04e32fc92f2cab64f15f07b09f1b78c9b7112f))
* **server:** dispatch a lone idle request without the coalesce window ([#1054](https://github.com/superlinked/sie/issues/1054)) ([256ad2e](https://github.com/superlinked/sie/commit/256ad2eee57e6b0112e11065c9ecf5829bf00b47))
* **server:** hand a failed load's error over from the load thread ([#1050](https://github.com/superlinked/sie/issues/1050)) ([5519aa3](https://github.com/superlinked/sie/commit/5519aa3417ffa3eb23d05ccead2dab189fd5d0f4))
* **server:** let a baked image serve models whose bundle dependencies it already ships ([#1049](https://github.com/superlinked/sie/issues/1049)) ([2bceca0](https://github.com/superlinked/sie/commit/2bceca044165653f1248a331d81c4a848ac02fa9))
* **server:** load LoRAs when an installed torchao is too old for PEFT ([#1058](https://github.com/superlinked/sie/issues/1058)) ([0649cc6](https://github.com/superlinked/sie/commit/0649cc66efc32dd3a86b6c2ee15e494494ed5e57))
* **server:** refuse a LoRA that cannot change any served output ([#968](https://github.com/superlinked/sie/issues/968)) ([8144b40](https://github.com/superlinked/sie/commit/8144b4045e4070d19db40c10806d7fb5f9c601e5))
* **server:** release a failed load after the task step that delivered its error ([#1039](https://github.com/superlinked/sie/issues/1039)) ([4a55858](https://github.com/superlinked/sie/commit/4a55858a30282795b982ff1d90ff84559c8263db))


### Performance Improvements

* **server:** compute MUVERA on the model device for TopK-Embed ([#1056](https://github.com/superlinked/sie/issues/1056)) ([e9b32bc](https://github.com/superlinked/sie/commit/e9b32bcf3ccf2e419db0d5b35ca29ea296e32df2))
* **server:** keep CUDA graph replay for base requests while a LoRA is loaded ([#1053](https://github.com/superlinked/sie/issues/1053)) ([8f9df91](https://github.com/superlinked/sie/commit/8f9df91a7998fb4dd045d0c8ae32da3de1852be9)), closes [#840](https://github.com/superlinked/sie/issues/840)

## [0.11.3](https://github.com/superlinked/sie/compare/v0.11.2...v0.11.3) (2026-11-27)


### Bug Fixes

* **release:** skip the onnxruntime-node CUDA download before every pnpm install ([#1035](https://github.com/superlinked/sie/issues/1035)) ([4b8a540](https://github.com/superlinked/sie/commit/4b8a540898e987379417286b00c04103beb0e4cf))

## [0.11.2](https://github.com/superlinked/sie/compare/v0.11.1...v0.11.2) (2026-11-26)


### Features

* accept reasoning_effort on chat completions ([#955](https://github.com/superlinked/sie/issues/955)) ([c570c1b](https://github.com/superlinked/sie/commit/c570c1b6889c36b7cb8b0314588770aa3ea03892))
* **examples:** run Codex CLI against SIE through /v1/responses ([#1018](https://github.com/superlinked/sie/issues/1018)) ([26e5af4](https://github.com/superlinked/sie/commit/26e5af49af946339814327d838be4ef5b90aa922))
* **gateway:** let a composition rewrite one answer into the OpenAI error envelope ([#1029](https://github.com/superlinked/sie/issues/1029)) ([39a76c8](https://github.com/superlinked/sie/commit/39a76c86d445234ba5adf31a67318adeb4190872))
* **gateway:** machine-readable model suggestions and response_format types ([#1012](https://github.com/superlinked/sie/issues/1012)) ([5e99caa](https://github.com/superlinked/sie/commit/5e99caa50486e1ae41ef2004a3ab5d7a98c16e8d))
* **gateway:** serve /v1/responses as a translation onto chat completions ([#1017](https://github.com/superlinked/sie/issues/1017)) ([c32eeab](https://github.com/superlinked/sie/commit/c32eeabe92f1282a418943b7f2b5fa901a86c3d4)), closes [#1013](https://github.com/superlinked/sie/issues/1013)
* **generation:** run grammar-constrained chat at a declared reasoning_effort ([#990](https://github.com/superlinked/sie/issues/990)) ([f01cb68](https://github.com/superlinked/sie/commit/f01cb6802b4dc3b27f5d805ffb8d6a448a8f0589))
* **models:** add lightonai/LightOnOCR-3-1B (SGLang default + markdown) ([#1009](https://github.com/superlinked/sie/issues/1009)) ([d7be537](https://github.com/superlinked/sie/commit/d7be537f75a027866272ddd2934ce76bd2838561))
* **models:** add LightOnOCR-3-0.8B ([#974](https://github.com/superlinked/sie/issues/974)) ([0ffffd1](https://github.com/superlinked/sie/commit/0ffffd125470fdf70593bcebd8b8d357097f6f98))
* **responses:** enforce strict function tools on /v1/responses ([#1030](https://github.com/superlinked/sie/issues/1030)) ([ac2d46f](https://github.com/superlinked/sie/commit/ac2d46fd8eaf068fca1e46d18e9f6d9e83e5d862))
* **sdk:** cover tools, streaming and reasoning effort in the responses helpers ([#1015](https://github.com/superlinked/sie/issues/1015)) ([45bdd5c](https://github.com/superlinked/sie/commit/45bdd5cfa5716162586f88bd57564a44a595d59c))
* **server:** serve /v1/responses as a translation onto chat completions ([#1016](https://github.com/superlinked/sie/issues/1016)) ([e508250](https://github.com/superlinked/sie/commit/e508250c2d2079e2b328a182f0b9cece4677948f)), closes [#1013](https://github.com/superlinked/sie/issues/1013)


### Bug Fixes

* carry logprobs and mark the cut-off item incomplete on /v1/responses ([#1020](https://github.com/superlinked/sie/issues/1020)) ([6ce1634](https://github.com/superlinked/sie/commit/6ce1634f77509a217b780420d7ad2ff90a4beab7))
* **chart:** keep rtx-pro-6000 as its own collector machine_profile ([#958](https://github.com/superlinked/sie/issues/958)) ([7f773dd](https://github.com/superlinked/sie/commit/7f773dd59f8714107ef99fe74be3b1a167012548))
* **decision:** token-accurate batch costs for decision adapters ([#978](https://github.com/superlinked/sie/issues/978)) ([91c778f](https://github.com/superlinked/sie/commit/91c778f4d50214bcc059a24d85394d4b946fabf5))
* **deps:** resolve new cargo-deny advisory failures ([#984](https://github.com/superlinked/sie/issues/984)) ([286e2e1](https://github.com/superlinked/sie/commit/286e2e1757cc93412ce14fbe2005c26be749e633))
* **deps:** update kube dependencies to 4.2.1 ([#1025](https://github.com/superlinked/sie/issues/1025)) ([4f95357](https://github.com/superlinked/sie/commit/4f9535703b6e2658e7c8e04a57742267f5c50ae0))
* **deps:** update url to 2.5.9 for RUSTSEC-2026-0592 ([#1003](https://github.com/superlinked/sie/issues/1003)) ([58102fa](https://github.com/superlinked/sie/commit/58102fa0d21b242b35ce75c3c2d58cd09672a396))
* **gateway:** accept and ignore metadata, store and service_tier on chat completions ([#973](https://github.com/superlinked/sie/issues/973)) ([e58777a](https://github.com/superlinked/sie/commit/e58777abb5eb3d16fa4db1940062fd6cb7529409)), closes [#972](https://github.com/superlinked/sie/issues/972)
* **gateway:** answer OpenAI-compatible routes in the OpenAI error envelope ([#1024](https://github.com/superlinked/sie/issues/1024)) ([b6abf94](https://github.com/superlinked/sie/commit/b6abf94331fa142ba8d1a9f436484de634e948b2))
* **gateway:** check tool parameter schemas as sent, without $ref expansion ([#1000](https://github.com/superlinked/sie/issues/1000)) ([a1b6297](https://github.com/superlinked/sie/commit/a1b629790bfd7314876397ecf961b8e1e33aafaa))
* **gateway:** keep X-SIE-RateLimit headers in the Messages error envelope ([#1019](https://github.com/superlinked/sie/issues/1019)) ([04f8ff1](https://github.com/superlinked/sie/commit/04f8ff1dcc7264f1613167c46d746fd01636a618))
* **gateway:** refuse an encode item with no content ([#1008](https://github.com/superlinked/sie/issues/1008)) ([32d47bf](https://github.com/superlinked/sie/commit/32d47bfc88214e2e64326a3286ef93ebb1aa3f82))
* **gateway:** refuse an operation the model does not support ([#1005](https://github.com/superlinked/sie/issues/1005)) ([3e09471](https://github.com/superlinked/sie/commit/3e09471fa92990b885bd6ae21467f8dd5f2f1875))
* **gateway:** refuse bodies without items or with a non-string text ([#1002](https://github.com/superlinked/sie/issues/1002)) ([cb8fa31](https://github.com/superlinked/sie/commit/cb8fa31e14126aa86e5cc022fddf772984be9615))
* **gateway:** refuse structurally invalid JSON schemas before dispatch ([#1011](https://github.com/superlinked/sie/issues/1011)) ([3cfed23](https://github.com/superlinked/sie/commit/3cfed236919e6b2116b54be95aa5010dd67a8a24))
* **gateway:** suggest model ids listed only with a profile ([#986](https://github.com/superlinked/sie/issues/986)) ([a23a94f](https://github.com/superlinked/sie/commit/a23a94ff00f19c02df8aacb0caab868900b459a2)), closes [#985](https://github.com/superlinked/sie/issues/985)
* **generation:** enforce strict function-tool arguments ([#1023](https://github.com/superlinked/sie/issues/1023)) ([dc9389a](https://github.com/superlinked/sie/commit/dc9389a67c76c395af68a4f93b9911b8e658e15b))
* **generation:** run a named reasoning_effort on grammar-constrained chat ([#991](https://github.com/superlinked/sie/issues/991)) ([17ed3d7](https://github.com/superlinked/sie/commit/17ed3d77786fedd5376ffcf08ab53a7d87b4e468))
* **models:** name a tool-call parser for Qwen3-4B-Instruct-2507 ([#957](https://github.com/superlinked/sie/issues/957)) ([3925d4f](https://github.com/superlinked/sie/commit/3925d4f248972424adc6ad6449394a24c9a1da7e))
* **models:** re-pin the KnowLine checkpoints to their rewritten upstream revisions ([#959](https://github.com/superlinked/sie/issues/959)) ([5548cfe](https://github.com/superlinked/sie/commit/5548cfe4eaece15c15fb2518e9086f0e4c2b6f11))
* **placement:** check boot evidence and receipts for every listed cell ([#995](https://github.com/superlinked/sie/issues/995)) ([1518299](https://github.com/superlinked/sie/commit/1518299aa6c6f8ad80b2d831115034c18137cb2c)), closes [#994](https://github.com/superlinked/sie/issues/994)
* **placement:** close the deferred review items on the applier and the Grafana Secret check ([#1028](https://github.com/superlinked/sie/issues/1028)) ([30ac755](https://github.com/superlinked/sie/commit/30ac75544e9f67d4e35d4ad6006e96abafb0d033)), closes [#903](https://github.com/superlinked/sie/issues/903)
* **sdk:** retry 503 KEY_STATE_UNAVAILABLE that carries Retry-After ([#965](https://github.com/superlinked/sie/issues/965)) ([3f84db7](https://github.com/superlinked/sie/commit/3f84db7cfd1533cf8c3ae4f52cf16c69822684c2))
* **server:** count an eviction that finishes during an OOM retry ([#987](https://github.com/superlinked/sie/issues/987)) ([26adb39](https://github.com/superlinked/sie/commit/26adb39377e9e72c5eac6a56095d511e5a770238))
* **server:** enforce parallel_tool_calls=false on non-streaming n&gt;1 candidates ([#960](https://github.com/superlinked/sie/issues/960)) ([1332c10](https://github.com/superlinked/sie/commit/1332c10c11cb2e27388125c3c181693453ad5583)), closes [#954](https://github.com/superlinked/sie/issues/954)
* **server:** finish a tool call cut by the token limit as length ([#971](https://github.com/superlinked/sie/issues/971)) ([8959a35](https://github.com/superlinked/sie/commit/8959a350a281fdc33e6b063b3ff2d7be4cbb5890))
* **server:** keep finish_reason length when reasoning exhausts the budget ([#950](https://github.com/superlinked/sie/issues/950)) ([216e41f](https://github.com/superlinked/sie/commit/216e41fce730f4c6b12d3a72cead885667406aa3))
* **server:** name the context window when the generation child refuses a chat request ([#1021](https://github.com/superlinked/sie/issues/1021)) ([17f7443](https://github.com/superlinked/sie/commit/17f744388087749ad4f10fee0bd138c1680dcfc0))
* **server:** omit default sample count from OpenAI upstream requests ([#1032](https://github.com/superlinked/sie/issues/1032)) ([4bd28e3](https://github.com/superlinked/sie/commit/4bd28e369334e6e38a8371dc9d322f332554b9f2))
* **server:** parse Gemma 4 tool calls and allow forced tool choice ([#953](https://github.com/superlinked/sie/issues/953)) ([df17788](https://github.com/superlinked/sie/commit/df1778818b5586fc08c5aab465387cf40915fa51))
* **server:** release a failed load and evict enough before the OOM retry ([#946](https://github.com/superlinked/sie/issues/946)) ([994ba71](https://github.com/superlinked/sie/commit/994ba711a871f9527a7d7d1b5a093679f029ef68))
* **server:** restore Docling "&lt;word&gt;sign" glyph names that docling-parse leaves unmapped ([#961](https://github.com/superlinked/sie/issues/961)) ([5639065](https://github.com/superlinked/sie/commit/56390658a4cb0abc7139918abefdf28d6350ee46))
* **server:** restore Docling "u" glyph names that docling-parse leaves unmapped ([#962](https://github.com/superlinked/sie/issues/962)) ([dbfda27](https://github.com/superlinked/sie/commit/dbfda27934f40f2e82b5a3cb827e8aeecda216a6))
* **server:** warm SGLang's sampling kernels before a generation model reports ready ([#964](https://github.com/superlinked/sie/issues/964)) ([c8f7ccd](https://github.com/superlinked/sie/commit/c8f7ccdb5d60ba75f734247e08563c65e8ecd0d5))


### Performance Improvements

* **server:** keep SGLang tvm_ffi kernels and reuse kept ninja builds in a new container ([#993](https://github.com/superlinked/sie/issues/993)) ([77461a3](https://github.com/superlinked/sie/commit/77461a320a2841108afa1c1f484415951171c44a))
* **server:** keep SGLang's JIT kernel builds in the kernel cache root ([#989](https://github.com/superlinked/sie/issues/989)) ([bfee97c](https://github.com/superlinked/sie/commit/bfee97c2eb3fce5640309d7b2a84328353332b57))
* **server:** ship FlashInfer's prebuilt JIT modules in the CUDA 12 SGLang bundles ([#992](https://github.com/superlinked/sie/issues/992)) ([0bf3f12](https://github.com/superlinked/sie/commit/0bf3f124cb962a2f08e6af476bb9f01947843d6e))
* **server:** ship FlashInfer's prebuilt JIT modules in the sglang-cu130 bundle ([#988](https://github.com/superlinked/sie/issues/988)) ([359516e](https://github.com/superlinked/sie/commit/359516ec950cf2dc616111e832b10da7353cdd23))

## [0.11.1](https://github.com/superlinked/sie/compare/v0.11.0...v0.11.1) (2026-11-11)


### Features

* add Cognee integration and memory primitives ([#915](https://github.com/superlinked/sie/issues/915)) ([b85d083](https://github.com/superlinked/sie/commit/b85d08348fb3545b37021b3d30c9fee4d409de36))
* **cognee:** add TypeScript integration and examples ([#921](https://github.com/superlinked/sie/issues/921)) ([7271948](https://github.com/superlinked/sie/commit/72719487cd6540c09c58c6c3e4d82d5a013598a6))
* **examples:** look up official numbers in the benchmark example ([#912](https://github.com/superlinked/sie/issues/912)) ([027153a](https://github.com/superlinked/sie/commit/027153ade739c2e47cd7015922f4cb70861b5bbd))
* **examples:** run the published-benchmarks example against your own server ([#889](https://github.com/superlinked/sie/issues/889)) ([991540b](https://github.com/superlinked/sie/commit/991540b0bfc75d19b1270cd03532032cd7d1cf72))
* **examples:** test a new model against an official number ([#898](https://github.com/superlinked/sie/issues/898)) ([3d62c0a](https://github.com/superlinked/sie/commit/3d62c0a818234c7584d2bcf4b0705cd36e9e7441))
* **examples:** time eight more website pages one request at a time ([#931](https://github.com/superlinked/sie/issues/931)) ([e91c9a2](https://github.com/superlinked/sie/commit/e91c9a28bc5353f2d625e507ffe6f55ab771b1ac))
* **examples:** time one request at a time beside the website's times ([#923](https://github.com/superlinked/sie/issues/923)) ([f11ec14](https://github.com/superlinked/sie/commit/f11ec14f87498e6f5109be01a614ec8aa223da46))
* **examples:** time the /detect page one request at a time ([#937](https://github.com/superlinked/sie/issues/937)) ([58748cd](https://github.com/superlinked/sie/commit/58748cdfb34995660249288847ee87340ba4b19c))
* **gateway:** name the replacement when a retired model id is requested ([#944](https://github.com/superlinked/sie/issues/944)) ([70fe04b](https://github.com/superlinked/sie/commit/70fe04b069297aba6c2a0734df84c8ca3eb739f8))
* **gateway:** suggest the closest visible model ids on MODEL_NOT_FOUND ([#942](https://github.com/superlinked/sie/issues/942)) ([a64c300](https://github.com/superlinked/sie/commit/a64c300fef40041bf084f8afca49a6f9bd11e94e))
* **models:** onboard meta-models/Muse-Glimmer-30B ([#888](https://github.com/superlinked/sie/issues/888)) ([e8aeb68](https://github.com/superlinked/sie/commit/e8aeb682281acabf79413964870db6ef2648849c))
* **placement:** add the sie_placement planner, tuner and cluster appliers ([#914](https://github.com/superlinked/sie/issues/914)) ([c2cf482](https://github.com/superlinked/sie/commit/c2cf482f94c66e41da6804a88a40400ca32ae25b))
* **placement:** add versioned planner input and plan schemas ([#904](https://github.com/superlinked/sie/issues/904)) ([ba4faf0](https://github.com/superlinked/sie/commit/ba4faf0f157e446cb816bb5355e4ac4a1e31771a))
* **server:** reuse decision adapters for Qwen and Gemma families ([#894](https://github.com/superlinked/sie/issues/894)) ([2c22434](https://github.com/superlinked/sie/commit/2c224342dbec762ba1b0e91e17c9313c3adcef38))
* **server:** share label classification across decision adapters ([#901](https://github.com/superlinked/sie/issues/901)) ([57b572e](https://github.com/superlinked/sie/commit/57b572e41710ed461d96e7a10c52925d8964e745))


### Bug Fixes

* **deps:** update rustix to 1.1.6 for RUSTSEC-2026-0486 ([#945](https://github.com/superlinked/sie/issues/945)) ([9442378](https://github.com/superlinked/sie/commit/9442378ce6d90bdb86288294f99e889d2a0618ec))
* **helm:** match reused chart archives by the chart they declare ([#933](https://github.com/superlinked/sie/issues/933)) ([32b55d3](https://github.com/superlinked/sie/commit/32b55d3fb5e243215a47e9c819d89209c976f88c))
* **models:** raise the Muse Glimmer default output budget to 16,384 tokens ([#897](https://github.com/superlinked/sie/issues/897)) ([06b10dc](https://github.com/superlinked/sie/commit/06b10dc1594c5d9dd6f43f9a073a7e86fcef087f))
* preserve native extraction token usage ([#900](https://github.com/superlinked/sie/issues/900)) ([aab8376](https://github.com/superlinked/sie/commit/aab837655282ab3721ac2464ace4fb743fa058ed))
* **sdk:** parse nested native content token usage ([#902](https://github.com/superlinked/sie/issues/902)) ([ae50f8d](https://github.com/superlinked/sie/commit/ae50f8dd1cff09731d3ccb3d4f96488240238f2e))
* **server:** keep memory free for full-size LightOnOCR-3-4B pages ([#891](https://github.com/superlinked/sie/issues/891)) ([4b104c2](https://github.com/superlinked/sie/commit/4b104c26d38b097a6204cfc9479b42b4da43a85d))
* **server:** keep Muse channel text from forming think and tool-call tags ([#935](https://github.com/superlinked/sie/issues/935)) ([d55df1a](https://github.com/superlinked/sie/commit/d55df1ae155eccd0498c55c49e60d811ca4d6759))
* **server:** render a null KnowLine noul criterion as its default ([#934](https://github.com/superlinked/sie/issues/934)) ([2a6c63a](https://github.com/superlinked/sie/commit/2a6c63a073fbd67adaab3a3e7278695cdda91ac9))
* **server:** report SGLang window refusals as client errors ([#896](https://github.com/superlinked/sie/issues/896)) ([5f21c08](https://github.com/superlinked/sie/commit/5f21c08b79473765418679a72a915b71e443750b))


### Performance Improvements

* **models:** cap LightOnOCR-3-4B SGLang pages at 5 MP ([#943](https://github.com/superlinked/sie/issues/943)) ([f8eee87](https://github.com/superlinked/sie/commit/f8eee874ed699d11be887ef93e8d42b406871c76))

## [0.11.0](https://github.com/superlinked/sie/compare/v0.10.1...v0.11.0) (2026-11-03)


### ⚠ BREAKING CHANGES

* **rust:** adopt maintained Candle ZIP 9 backport ([#765](https://github.com/superlinked/sie/issues/765))

### Features

* **adapters:** add explicit BERT CrossEncoder runtime LoRA ([#775](https://github.com/superlinked/sie/issues/775)) ([b35cfc6](https://github.com/superlinked/sie/commit/b35cfc6ee048892c7cd322d1acfdadce2272f34e))
* **adapters:** add explicit GLiNER2 entity runtime LoRA ([#789](https://github.com/superlinked/sie/issues/789)) ([dca37b7](https://github.com/superlinked/sie/commit/dca37b7a1b9efafe2282398dd67eaed85eb4609d))
* **adapters:** extend explicit runtime LoRA to XLM-R rerankers ([#787](https://github.com/superlinked/sie/issues/787)) ([0fd7c9a](https://github.com/superlinked/sie/commit/0fd7c9a93af39f5ea6b2f98e893db43061524cfd))
* **adapters:** make CrossEncoder runtime LoRA explicitly opt in ([fc7eeac](https://github.com/superlinked/sie/commit/fc7eeac318d429a34b9660311d72007fae077c25))
* **adapters:** support Perplexity decision checkpoints ([#791](https://github.com/superlinked/sie/issues/791)) ([0521464](https://github.com/superlinked/sie/commit/0521464ef236d6b98750848e77b16dfd589cfa3d))
* **api:** report locally ready LoRA adapters ([c432d4c](https://github.com/superlinked/sie/commit/c432d4c4df126bfded6647be076442d3a4196512))
* **api:** serve declared runtime LoRAs on direct generation routes ([a1f82eb](https://github.com/superlinked/sie/commit/a1f82ebebb8dc250f0aa11fab16e64f2c008f75a))
* **api:** support System One and OpenAI Decisions clients ([9f22374](https://github.com/superlinked/sie/commit/9f223745c9d7f1afecae740f3ff0d0ff5b18c8a2))
* **cross-encoder:** add declared runtime LoRA lifecycle ([3bc2c41](https://github.com/superlinked/sie/commit/3bc2c41c9119797d95da713a17e51e6453a2f584))
* **examples:** repeat the published benchmark numbers from one client ([#880](https://github.com/superlinked/sie/issues/880)) ([12376be](https://github.com/superlinked/sie/commit/12376be1d3de51b81d156561711c67b48f87276e))
* **examples:** replay the published fixed-rate performance records from one client ([#881](https://github.com/superlinked/sie/issues/881)) ([31ecf76](https://github.com/superlinked/sie/commit/31ecf76155d1d8763976971f3312c9e798fe2eea))
* **examples:** run the OpenCode example on one GPU with Qwen3.8-27B-FP8 ([#756](https://github.com/superlinked/sie/issues/756)) ([f886c03](https://github.com/superlinked/sie/commit/f886c035b60a6ed9610a61dacb61e0ecd772014a))
* **examples:** run the OpenCode example on self-hosted SIE with an OpenRouter upstream ([#735](https://github.com/superlinked/sie/issues/735)) ([1760536](https://github.com/superlinked/sie/commit/17605365a1721e6a4d12dcd34d927092e2e9ef64))
* **examples:** train cost-aware routers on BBEH outcomes ([#795](https://github.com/superlinked/sie/issues/795)) ([b44c475](https://github.com/superlinked/sie/commit/b44c47516faae7c12f857f28c5389a9b1255deb4))
* **examples:** translate one product string with Hy-MT2 1.8B ([#862](https://github.com/superlinked/sie/issues/862)) ([4689199](https://github.com/superlinked/sie/commit/468919977413481b8c55ca1678e0d020742b79b2))
* **examples:** try a local System One model with the TypeSafe SDK ([1b11f4c](https://github.com/superlinked/sie/commit/1b11f4cd67090ef0ec63c1ba4a5da1841dd7c012))
* **examples:** validate the published-benchmarks example against two records ([#885](https://github.com/superlinked/sie/issues/885)) ([142a6e6](https://github.com/superlinked/sie/commit/142a6e67c045c7aef2dda67bd4178186bed6f11d))
* **gateway:** add OpenAI-compatible decisions endpoint ([188333a](https://github.com/superlinked/sie/commit/188333a145aaec2ad5a0ec435019760d80555c9b))
* **gateway:** count /v1/systemone under the extract metrics label ([cea23d9](https://github.com/superlinked/sie/commit/cea23d93a9a7cf3dca9edc0be8234a1debb4b9d0))
* **gateway:** serve the Anthropic Messages API on /v1/messages ([#753](https://github.com/superlinked/sie/issues/753)) ([1f9e0ff](https://github.com/superlinked/sie/commit/1f9e0ff648b0da576b77e288b7480e345aa6490e))
* **gateway:** serve the System One-compatible /v1/systemone ([562b8e6](https://github.com/superlinked/sie/commit/562b8e6b9db1a3ce7ac24f6d23753a414212921d))
* **gliformer:** add opt-in exact encoder CUDA graphs ([#796](https://github.com/superlinked/sie/issues/796)) ([a206d16](https://github.com/superlinked/sie/commit/a206d169a6522905eed840d0c3e01c708c72488f))
* **helm:** add extraInitContainers and extraVolumes to worker pods ([#809](https://github.com/superlinked/sie/issues/809)) ([b94c193](https://github.com/superlinked/sie/commit/b94c1938dc9f3dc4a687243cbd32f97c9492355a))
* **helm:** generate gateway and worker tokens behind default-off values ([#750](https://github.com/superlinked/sie/issues/750)) ([2e6350e](https://github.com/superlinked/sie/commit/2e6350e8e3e80d4b52a60c82bac6dae3be74b1e9))
* **models:** add ibm-granite/granite-speech-5.0-2b for speech-to-text extraction ([3724719](https://github.com/superlinked/sie/commit/3724719e1c48bdfd4e4a7e71df01631ff5beef19))
* **models:** add perplexity-ai/pplx-decider-flash-v1.2 and serve format-2 joint-protocol checkpoints ([93efb56](https://github.com/superlinked/sie/commit/93efb5605537118f94bfaf9f57baa45706855ffc))
* **models:** add VAGOsolutions/SauerkrautLM-MoEdernColBERT-115M ([d278019](https://github.com/superlinked/sie/commit/d278019c43deebf16d5875428377ad956a876d5d))
* **models:** add VAGOsolutions/SauerkrautLM-MoEdernColBERT-115M ([b5f9c78](https://github.com/superlinked/sie/commit/b5f9c78f4559f36b024301d36eeb1f9097c7ead1))
* **models:** onboard xiaomi-research/Xiaomi-OCR-0 ([#875](https://github.com/superlinked/sie/issues/875)) ([96a905c](https://github.com/superlinked/sie/commit/96a905c57c364e4d6891536ac60feb302401f531))
* **models:** report description and release_date in /v1/models ([12276f5](https://github.com/superlinked/sie/commit/12276f513f2dbc12ca28f03a134de8c0527a4fc7))
* **sdk:** add system_one to the Python and TypeScript clients ([85b72f8](https://github.com/superlinked/sie/commit/85b72f86f7274907204f3ad7435183127adc6324))
* **sdk:** report credits with up to six decimals in optional string fields ([#820](https://github.com/superlinked/sie/issues/820)) ([f27d528](https://github.com/superlinked/sie/commit/f27d528fca7daa272f03c9e5590014846849ce84))
* **server:** add a System One-compatible POST /v1/systemone ([3fad998](https://github.com/superlinked/sie/commit/3fad998ad759d4def19c5561b1ba67105ab8be80))
* **server:** add a text adapter and catalog entry for embeddinggemma-2 ([#874](https://github.com/superlinked/sie/issues/874)) ([78c5314](https://github.com/superlinked/sie/commit/78c531466625f2c8f686a80a358ba282f4cd036f))
* **server:** add LightOnOCR-3 Markdown output profile ([0e3bdea](https://github.com/superlinked/sie/commit/0e3bdead937a89f95c012eeafc25ba67814d23d4))
* **server:** add OpenAI Decisions compatibility for text models ([5cebd87](https://github.com/superlinked/sie/commit/5cebd8791d251def5384c823f1c3e104fd20093e))
* **server:** add opt-in bounded batch progress ([#806](https://github.com/superlinked/sie/issues/806)) ([63d0a4b](https://github.com/superlinked/sie/commit/63d0a4b0b9a7cd22c50d850b7d2037e81a0f663a))
* **server:** add opt-in runtime LoRA for native decision models ([81ab717](https://github.com/superlinked/sie/commit/81ab7177d3a611db0fea9f21361dcb9636d6f4b6))
* **server:** add opt-in token auth and warn about exposed servers ([#751](https://github.com/superlinked/sie/issues/751)) ([2d56a66](https://github.com/superlinked/sie/commit/2d56a6619eb51b3c2d0d2e49aea77ec608792676))
* **server:** add SIE_TELEMETRY_ENABLED and announce the 0.13.0 opt-in default ([#747](https://github.com/superlinked/sie/issues/747)) ([09b62a3](https://github.com/superlinked/sie/commit/09b62a323dd99ef42bd301de677b7c07ee63f1ae))
* **server:** forward images and model chat-template kwargs to OpenAI-compatible upstream chat ([#866](https://github.com/superlinked/sie/issues/866)) ([5383e6c](https://github.com/superlinked/sie/commit/5383e6c86138ea5a65cb84f769dc2d8b4633d82f))
* **server:** let the fake engine answer chat with scripted tool calls, and run the agent-loop check in CI ([#739](https://github.com/superlinked/sie/issues/739)) ([055c5bd](https://github.com/superlinked/sie/commit/055c5bd2abfbcec6d5ce67129c300015f18060a5))
* **server:** load declared SGLang LoRAs on demand ([d5e024a](https://github.com/superlinked/sie/commit/d5e024ad3ba6127b1ee176e2c85c794b76077888))
* **server:** release SGLang embeddings and unify Qwen3 defaults ([#845](https://github.com/superlinked/sie/issues/845)) ([81dec29](https://github.com/superlinked/sie/commit/81dec2956d727516ae55ca3df6b4e0d05d8a98af))
* **server:** serve the Anthropic Messages API on sie-server ([#815](https://github.com/superlinked/sie/issues/815)) ([b80a029](https://github.com/superlinked/sie/commit/b80a0292fee27c25da7fd606776a5e24cdac3aac))
* **server:** support runtime LoRA for native decision models ([7f0703b](https://github.com/superlinked/sie/commit/7f0703bd202f46540bf4cc89ecdb9bcb250bc4b0))
* **sglang:** load declared LoRA adapters on demand ([6ae6f6c](https://github.com/superlinked/sie/commit/6ae6f6c6c7ac7ac8d18f07a756242084b8344188))


### Bug Fixes

* address the follow-up findings from the [#811](https://github.com/superlinked/sie/issues/811) auth review ([#818](https://github.com/superlinked/sie/issues/818)) ([e566b05](https://github.com/superlinked/sie/commit/e566b05a50c1f6ff245079877ef716cd4ded1875))
* **api:** check tool names on every chat route and report an upstream refusal as a 400 ([#737](https://github.com/superlinked/sie/issues/737)) ([dadd7a0](https://github.com/superlinked/sie/commit/dadd7a0fe65060408076dc7308fd02af5e4761b5))
* **api:** normalize LoRA request selectors across clients and gateways ([23204d8](https://github.com/superlinked/sie/commit/23204d8b9fb25871340dc4ad2c3f8c8e3bbbdd6a))
* **api:** normalize LoRA request selectors across clients and gateways ([5ef20bf](https://github.com/superlinked/sie/commit/5ef20bf63d5f1423173826b2113ea992c576394c))
* **api:** preserve LoRA selector semantics across wire encodings ([81faec6](https://github.com/superlinked/sie/commit/81faec66b17bd4f0fdc9c1cc5a315e00e1eb54ec))
* **api:** refresh model metadata and scope usage checks ([24d4d0f](https://github.com/superlinked/sie/commit/24d4d0fc553fd2e836c56c8dbb388c5916f5cf0b))
* **api:** tell the caller why a remote upstream refused, without naming it ([#744](https://github.com/superlinked/sie/issues/744)) ([f52781a](https://github.com/superlinked/sie/commit/f52781a5bdd37c87d5db1427861f0c0585373e00))
* **benchmarks:** account for detached resident LoRA tensors ([f06f414](https://github.com/superlinked/sie/commit/f06f414a989eabb034145eaaeab8035f87273f6a))
* **benchmarks:** bind worker waits to qualification limits ([a2932d8](https://github.com/superlinked/sie/commit/a2932d81ef0894d3270a26350a2cd0703fa66a82))
* **benchmarks:** bound cross-encoder evidence size ([445c5b3](https://github.com/superlinked/sie/commit/445c5b303a15e852bd094505e0021fe8eb4768e0))
* **benchmarks:** fail closed on final cleanup reporting errors ([56bd852](https://github.com/superlinked/sie/commit/56bd8525f6baea91a72ac962bf369cda184ea7bb))
* **benchmarks:** observe direct cross-encoder forwards ([7919cfd](https://github.com/superlinked/sie/commit/7919cfd86a7138f1a097c88a6fdff04a17c895bb))
* **benchmarks:** preserve shutdown after process inspection errors ([c3017d5](https://github.com/superlinked/sie/commit/c3017d583c74ab704825b3e1fbe1afeb659acfc6))
* **benchmarks:** retain cleanup evidence on inspection errors ([9fc2ce5](https://github.com/superlinked/sie/commit/9fc2ce528e700aef7635db2d6f1c30b652ade7a4))
* **benchmarks:** retain lightweight response evidence safely ([84e2b18](https://github.com/superlinked/sie/commit/84e2b18bade8aa504bb153f7a33e7c06aa115860))
* **bench:** preserve empty LoRA slot evidence ([86d0442](https://github.com/superlinked/sie/commit/86d04424761cb95532091b10a5044a83ad7c2adc))
* **bench:** validate runtime LoRA profile setup ([f97830f](https://github.com/superlinked/sie/commit/f97830f1877eec6773c76123cc95dbba146a19a7))
* **bundles:** bind saved bundle locks to third-party root versions ([#886](https://github.com/superlinked/sie/issues/886)) ([fb2fac2](https://github.com/superlinked/sie/commit/fb2fac2082914d29dcd3855015e4cff8cd99f35e))
* **bundles:** require transformers 5.19 in the transformers5 bundle ([6a0d7b6](https://github.com/superlinked/sie/commit/6a0d7b6d6a2bf6b1eb19ffa15107d1bb3d5fcaca))
* **cache:** confine cluster downloads to their destination ([0c34750](https://github.com/superlinked/sie/commit/0c347501aba5595e19a327a8630b25921a517400))
* **cache:** confine cluster downloads to their destination ([0c34750](https://github.com/superlinked/sie/commit/0c347501aba5595e19a327a8630b25921a517400))
* **cache:** confine cluster downloads to their destination ([47133d2](https://github.com/superlinked/sie/commit/47133d241b4ea373551d5f0c98760701ce660700))
* **cli:** honor the configured Hub fallback policy ([17a88bb](https://github.com/superlinked/sie/commit/17a88bb4b86722c09d8095d335356bbc5e4b578d))
* **cli:** keep cluster cache URLs out of startup output ([10ea83b](https://github.com/superlinked/sie/commit/10ea83bd157692f902d9206c43f1b3487ba2c92c))
* **cli:** preserve configured cache and Hub fallback policy ([#828](https://github.com/superlinked/sie/issues/828)) ([a52579f](https://github.com/superlinked/sie/commit/a52579fbb3cae62c185318b04bf4739746720b99))
* **cli:** preserve environment cache settings ([a52579f](https://github.com/superlinked/sie/commit/a52579fbb3cae62c185318b04bf4739746720b99))
* **cli:** preserve environment cache settings ([e7f0c29](https://github.com/superlinked/sie/commit/e7f0c296cf84ebaa56eb78982de38b98d6df0790))
* count each temporary token link once and correct the repeated-Authorization warning ([#811](https://github.com/superlinked/sie/issues/811)) ([ad4af56](https://github.com/superlinked/sie/commit/ad4af56fb0a3dd4beb2617a77784cf850bac94e1))
* **cross-encoder:** detach resident adapters from base execution ([ac29fa1](https://github.com/superlinked/sie/commit/ac29fa1595711af0e01e2b7c421f1600aa4087a6))
* **ctranslate2:** rejoin French elision only for a French target ([4488cc0](https://github.com/superlinked/sie/commit/4488cc041e300d67014cdedf234803aba6d5b7cc))
* **deps:** patch ctutils and Tokio security advisories ([3415133](https://github.com/superlinked/sie/commit/341513396ab236eb4290672b8f1f307537072926))
* **deps:** update Rust security locks ([#846](https://github.com/superlinked/sie/issues/846)) ([38ef58d](https://github.com/superlinked/sie/commit/38ef58def03948b2f8098e2ff64f495c14beab82))
* **deps:** update rustls for October security advisories ([#734](https://github.com/superlinked/sie/issues/734)) ([bb8bdfe](https://github.com/superlinked/sie/commit/bb8bdfee78562b9fc3ed0728fd56a4f7c4bda009))
* **deps:** update worker TLS locks for emSign advisories ([d84f169](https://github.com/superlinked/sie/commit/d84f16919199f75ee015f40e8d5e21caca7f94e7))
* **deps:** update workspace TLS locks for emSign advisories ([e534137](https://github.com/superlinked/sie/commit/e534137e4989c4312456578792048ce40f04d79f))
* **examples:** itemize router costs and validate Cloud fee labels ([a8d14bb](https://github.com/superlinked/sie/commit/a8d14bb6aa4e0474bd7cfb1dbc0852096ab41e64))
* **examples:** let the agent-loop check wait out a busy endpoint ([#743](https://github.com/superlinked/sie/issues/743)) ([461c5a5](https://github.com/superlinked/sie/commit/461c5a58b12ffc1e017f165beb6fb2c61a5962af))
* **gateway:** keep grammar-constrained requests on a named remote profile ([#867](https://github.com/superlinked/sie/issues/867)) ([335021a](https://github.com/superlinked/sie/commit/335021a58e96f341e71f056f50dcf8296aa6d5e3))
* **gateway:** keep typed decision not-found errors indistinguishable ([f124a99](https://github.com/superlinked/sie/commit/f124a99183a8a7e3e564a699158882df4a9e19a2))
* **gateway:** report invalid LoRA selector fields ([b4f642e](https://github.com/superlinked/sie/commit/b4f642e3400ee23c6af0d41ae84f016f58252e8e))
* **gateway:** resolve configured aliases for typed decisions ([27eecf0](https://github.com/superlinked/sie/commit/27eecf055eee6ab921e5996525fd40bac69ea123))
* **gateway:** resolve configured aliases for typed decisions ([714d85b](https://github.com/superlinked/sie/commit/714d85bc81ee0dbad04094d12fc7ee02d3a6b6f9))
* **gliner2:** count compiled inference prompts ([#794](https://github.com/superlinked/sie/issues/794)) ([f3b34e2](https://github.com/superlinked/sie/commit/f3b34e2dd88df74d4cc62c1446d28982c769f6ea))
* **gliner2:** support span extraction and entity LoRA on 2.0 ([#799](https://github.com/superlinked/sie/issues/799)) ([98ece06](https://github.com/superlinked/sie/commit/98ece0617af23f832dfc054623e2e77ece3e979a))
* **helm:** reject mismatched trust-manager TLS namespaces ([#783](https://github.com/superlinked/sie/issues/783)) ([25bd316](https://github.com/superlinked/sie/commit/25bd316f12531f4241fd982cc2c45d819e422a1c))
* **helm:** require worker auth capability before startup ([bcd15f4](https://github.com/superlinked/sie/commit/bcd15f46e62d3ef716242faad20f1314bb327823))
* **helm:** require worker auth capability before startup ([1e8f561](https://github.com/superlinked/sie/commit/1e8f5615c2bd762e1ffe6a1d5aeeae63e617c98e))
* **helm:** separate bundled dependency credential keys ([#782](https://github.com/superlinked/sie/issues/782)) ([ac600a5](https://github.com/superlinked/sie/commit/ac600a51d1c5ea2af17d495b38e896dd3472b3cc))
* honor offline cache policy for decision checkpoints ([4e8d7ba](https://github.com/superlinked/sie/commit/4e8d7bafd05a1c5b77d4ea827d4507f205db57cd))
* keep chat streams alive through long tool calls ([#746](https://github.com/superlinked/sie/issues/746)) ([00d7d73](https://github.com/superlinked/sie/commit/00d7d732f0ac2ae74fc887c286c432f027d39277))
* **lora:** integrate profile-scoped selector corrections ([37cba87](https://github.com/superlinked/sie/commit/37cba87cbe3d65c80118454237acd074c80f3a21))
* **lora:** preserve profile defaults and report selector errors ([a08f9af](https://github.com/superlinked/sie/commit/a08f9af6a65d637c1e99ec74a7c16e47af39580a))
* **lora:** resolve adapters through configured artifact caches ([#833](https://github.com/superlinked/sie/issues/833)) ([e251cac](https://github.com/superlinked/sie/commit/e251cac9122faa67a111718352011d59820c62ef))
* **lora:** resolve adapters through configured caches ([e251cac](https://github.com/superlinked/sie/commit/e251cac9122faa67a111718352011d59820c62ef))
* **lora:** resolve adapters through configured caches ([3dde949](https://github.com/superlinked/sie/commit/3dde949125c4257c70bd0d1f30f6db7c092cc27e))
* **models:** keep list metadata on the System One models only ([f19048f](https://github.com/superlinked/sie/commit/f19048fd9640cc51790a1726e196c738fe93ef0b))
* **models:** restore SGLang KV capacity for Mistral embedders and GLM-OCR ([#853](https://github.com/superlinked/sie/issues/853)) ([be5501a](https://github.com/superlinked/sie/commit/be5501ad84ba73811c121df7683b99a67dbb14aa))
* **models:** undo Moses entity escaping in MADLAD-400 output ([89f5cc5](https://github.com/superlinked/sie/commit/89f5cc5b0f9f955628790991bc6269ef67a63797))
* **models:** undo Moses entity escaping in MADLAD-400 output ([bee4ec0](https://github.com/superlinked/sie/commit/bee4ec0b047966db88064d91c8d56d929370f0a4))
* narrow nullable CrossEncoder models at load time ([6466ffd](https://github.com/superlinked/sie/commit/6466ffd65c3bf090f4876f6ca26db0d4ea5203b4))
* refresh LoRA recency after worker selection ([fc3f4f4](https://github.com/superlinked/sie/commit/fc3f4f4fba4ee5c33fbc9b19c90431ad61f645d9))
* **rust:** adopt maintained Candle ZIP 9 backport ([#765](https://github.com/superlinked/sie/issues/765)) ([175d226](https://github.com/superlinked/sie/commit/175d226be52759f92555c9540b3564d8d5a6caa7))
* **score:** honor profile LoRA selections ([4a92dc1](https://github.com/superlinked/sie/commit/4a92dc106296df133d0698c5961c5c7e555fc518))
* **score:** honor profile LoRA selections ([7423f5f](https://github.com/superlinked/sie/commit/7423f5fb3fafdcb329b2c8128e59e7b8c420e710))
* **sdk:** reject incomplete generation streams ([118ba91](https://github.com/superlinked/sie/commit/118ba911853ce5f279183c98d138b7279dd43e08))
* **sdk:** reject incomplete Python generation streams ([8ff968c](https://github.com/superlinked/sie/commit/8ff968c71b62c8909094da1b581c4101c94468bc))
* **sdk:** reject truncated TypeScript generation streams ([f1bdaf9](https://github.com/superlinked/sie/commit/f1bdaf93f909df8b9af9e6d331cf96bed02c2fc4))
* **sdk:** retain encode timing and call-local trace context ([#733](https://github.com/superlinked/sie/issues/733)) ([7eb2f08](https://github.com/superlinked/sie/commit/7eb2f08c30a9f8283fa8e46b79176456fb5bd4e0))
* **security:** enforce explicit trust for local ST modules ([33e137e](https://github.com/superlinked/sie/commit/33e137edcb74f8e1d9c7103e0469f832d95cb5e1))
* **security:** enforce explicit trust for local ST modules ([#803](https://github.com/superlinked/sie/issues/803)) ([71b0c54](https://github.com/superlinked/sie/commit/71b0c54c7b7db76fd42accce60ee7f098058ba4e))
* **server:** address the run-2 findings of the [#818](https://github.com/superlinked/sie/issues/818) auth review ([#821](https://github.com/superlinked/sie/issues/821)) ([9102b11](https://github.com/superlinked/sie/commit/9102b1123ce9fc88c41bb87833c37adbd5062908))
* **server:** admit explicit typed-decision LoRA adapters ([788faf7](https://github.com/superlinked/sie/commit/788faf741e81296dcba5e250de911e2146247043))
* **server:** admit serving artifacts from the Hugging Face shared blob store ([#812](https://github.com/superlinked/sie/issues/812)) ([53ba100](https://github.com/superlinked/sie/commit/53ba100d7ee425df43d922d043ff3de05b6836d5))
* **server:** align BGE Flash profiles with FP16 default ([975d530](https://github.com/superlinked/sie/commit/975d5309ba3af9eaeb13725b20dcf10d906c3e2a))
* **server:** align BGE Flash profiles with FP16 default ([54f308b](https://github.com/superlinked/sie/commit/54f308b6b9c6d3b0fe9b67ee9650d8375bed808b))
* **server:** align mapped BERT weights before Apple CPU inference ([#792](https://github.com/superlinked/sie/issues/792)) ([eebce1d](https://github.com/superlinked/sie/commit/eebce1dd79f0f91ab428f0af212eb2a02d0cb332))
* **server:** allow opting out of TF32 at startup ([#825](https://github.com/superlinked/sie/issues/825)) ([c296b96](https://github.com/superlinked/sie/commit/c296b9620aa48d06a21fea08bfa6ed21e3779f64))
* **server:** constrain bundle image installs to uv.lock ([#653](https://github.com/superlinked/sie/issues/653)) ([e920e64](https://github.com/superlinked/sie/commit/e920e64e6f8c717c4d47a7077a96eff2b18c9e53))
* **server:** count GLiNER long-word tokens once across windows ([8f36b97](https://github.com/superlinked/sie/commit/8f36b978f92d9d53080644ab640c64a49cc9e284))
* **server:** declare the H100 class NV-Embed-v2 needs ([#817](https://github.com/superlinked/sie/issues/817)) ([271a5a9](https://github.com/superlinked/sie/commit/271a5a90df5b8aba4e59914ce9d39832642ce8d0))
* **server:** fit the Qwen3.6-27B h100 NEXTN profile on one H100 ([#816](https://github.com/superlinked/sie/issues/816)) ([2af9d8c](https://github.com/superlinked/sie/commit/2af9d8c1731639de3c0ff3b5a2bf5967e9773ea7))
* **server:** forward independent GTE remote-code revisions ([755058c](https://github.com/superlinked/sie/commit/755058ca0bdf81418f005836c09dccc03a085847))
* **server:** forward independent GTE remote-code revisions ([8dd574d](https://github.com/superlinked/sie/commit/8dd574d6488c050e6ab70976b9d6a562b69a4f75))
* **server:** guard OpenCLIP before model construction ([0062790](https://github.com/superlinked/sie/commit/0062790bd831e428b84d12195cefd117028f49b2))
* **server:** guard SGLang parent preprocessing ([166f506](https://github.com/superlinked/sie/commit/166f50627a4efc051b52f98777e4a1d63b45f08d))
* **server:** guard Transformers 4 model loading ([ae3796b](https://github.com/superlinked/sie/commit/ae3796b09ac0da81f18af3d52c743a5fc4d049dd))
* **server:** guard Transformers 4 model loading ([ae3796b](https://github.com/superlinked/sie/commit/ae3796b09ac0da81f18af3d52c743a5fc4d049dd))
* **server:** guard Transformers 4 model loading ([1c452fd](https://github.com/superlinked/sie/commit/1c452fd97640233fb96f72088a556237bf709bd3))
* **server:** keep the visible answer of a thinking model on the MLX chat path ([#736](https://github.com/superlinked/sie/issues/736)) ([a5d1076](https://github.com/superlinked/sie/commit/a5d10769564c4efe1a07c88b342fcb95b384eedc))
* **server:** load only the LoRA adapters a model declares ([#752](https://github.com/superlinked/sie/issues/752)) ([d183404](https://github.com/superlinked/sie/commit/d1834041fcadbc0976cbb928e33d03dcb2ec08c6))
* **server:** load snowflake-arctic-embed-m-v2.0 without xformers ([#813](https://github.com/superlinked/sie/issues/813)) ([c03b06c](https://github.com/superlinked/sie/commit/c03b06c9ceab04e19113d4d24f453d97bb95b688))
* **server:** log why a remote chat call failed, and warn when an upstream key is unset ([#738](https://github.com/superlinked/sie/issues/738)) ([cd21333](https://github.com/superlinked/sie/commit/cd21333a6ce000fe79d1a328ce54f94d314f9a80))
* **server:** match BGE Flash native embedding addition order ([fab8afd](https://github.com/superlinked/sie/commit/fab8afd6bca1b50db60141a1d92b0dd74273ae56))
* **server:** match BGE Flash native embedding addition order ([59bfe78](https://github.com/superlinked/sie/commit/59bfe7869cf08f522a07912dba91525c0c262d5f))
* **server:** meter compiled GLiNER2 document windows ([#797](https://github.com/superlinked/sie/issues/797)) ([b68fe36](https://github.com/superlinked/sie/commit/b68fe3607c5c2debc541697caf7ed06041e3c89d))
* **server:** normalize partial QKV LoRA adapters for SGLang ([922e62a](https://github.com/superlinked/sie/commit/922e62a616995c37c034a9d747ea0b9bfb1e75ec))
* **server:** parse LoRA request aliases consistently ([b103712](https://github.com/superlinked/sie/commit/b1037122d2f3855d63f3a48346ddcfcf204434b9))
* **server:** pin OpenSearch GTE model code independently ([b350a98](https://github.com/superlinked/sie/commit/b350a980dbf7f8c59cdd5edd4a6fae40247f790f))
* **server:** pin OpenSearch GTE model code independently ([af685ce](https://github.com/superlinked/sie/commit/af685ce27fcfddcf07af81ced487c4fd43a3486d))
* **server:** pin supported sentence transformers loader ([11d3802](https://github.com/superlinked/sie/commit/11d3802f12305907bfdf699850b37bea7002276f))
* **server:** preserve decision error envelopes for malformed outputs ([5d8f4bc](https://github.com/superlinked/sie/commit/5d8f4bc19e475ec53abac778129598c2341b9a09))
* **server:** preserve GLiNER word pieces across windows ([acbd679](https://github.com/superlinked/sie/commit/acbd6792153bdf0bb4f23ee6261313c108a06823))
* **server:** recheck token links across the scan and warn only for authenticated repeats ([#760](https://github.com/superlinked/sie/issues/760)) ([81922aa](https://github.com/superlinked/sie/commit/81922aaeb668af7cdae9c48140d1c38be96bc6d4))
* **server:** refuse what a chat backend cannot serve in the gateway's words ([#823](https://github.com/superlinked/sie/issues/823)) ([fb06db0](https://github.com/superlinked/sie/commit/fb06db07a5740da4708e0c4febe441ac77f079fc))
* **server:** regenerate runtime LoRA model contract ([c1af5bf](https://github.com/superlinked/sie/commit/c1af5bf53c3dc77598cfc27cb9f0dd1e28903c88))
* **server:** register runtime LoRA modules in their bundles ([9459c77](https://github.com/superlinked/sie/commit/9459c771f6f14f1937c2fb217bde53fb209254ce))
* **server:** reject unknown numeric LoRA configuration fields ([318ef81](https://github.com/superlinked/sie/commit/318ef81f7bbfd3f3d218ad09f6e1a75f6382e1e0))
* **server:** render chat tools as sent on the single-server route ([#814](https://github.com/superlinked/sie/issues/814)) ([fabf094](https://github.com/superlinked/sie/commit/fabf0941258c4448b1755f409206b8e55c8fa680))
* **server:** resolve declared LoRA profile defaults ([21ec205](https://github.com/superlinked/sie/commit/21ec205720bbc919ae91054d48c5a9d07c354a8e))
* **server:** retain picture text in Docling exports ([#754](https://github.com/superlinked/sie/issues/754)) ([39184b5](https://github.com/superlinked/sie/commit/39184b5567758831ef80c74a0a81501e4472874b))
* **server:** roll back a failed LoRA attach and keep adapter sources out of errors ([#758](https://github.com/superlinked/sie/issues/758)) ([6d4371c](https://github.com/superlinked/sie/commit/6d4371ccff76815bf7bdbc334d2c521eaea3035b))
* **server:** send a queued native prompt to a chat-only upstream as one user turn ([#871](https://github.com/superlinked/sie/issues/871)) ([b8c557b](https://github.com/superlinked/sie/commit/b8c557b9144d61d0ef7ed369d52f34158b4f4710))
* **server:** skip the unknown-token id in the ColBERT punctuation skiplist ([b078a94](https://github.com/superlinked/sie/commit/b078a94c5573e28942b886bc56d2bd30445280af))
* **server:** stop sending the OS user, cwd and pid on /ws/status ([#745](https://github.com/superlinked/sie/issues/745)) ([1570745](https://github.com/superlinked/sie/commit/1570745251b005c13c8c239494b00d38dee71f7f))
* **server:** support partial QKV LoRA adapters in SGLang ([1f686b4](https://github.com/superlinked/sie/commit/1f686b45a4a5c861c81700327a2ca06639211666))
* **server:** use cluster cache for decision and entity LoRA ([dd20d51](https://github.com/superlinked/sie/commit/dd20d51aaed6cb2b6eb092f8fb3c5b973cb1aaa3))
* **server:** use full precision for GLiNER PII default profile ([b481950](https://github.com/superlinked/sie/commit/b481950c8fed37341903e25b392d977b93b39100))
* **server:** use full precision for GLiNER PII default profile ([33ff77c](https://github.com/superlinked/sie/commit/33ff77cedfc73253c77abe9bf912b946fb5d7341))
* **server:** validate GLiNER2 prompts before document work ([#793](https://github.com/superlinked/sie/issues/793)) ([2281ba8](https://github.com/superlinked/sie/commit/2281ba860f3c530d36e6f19d638b624bededef26))
* **server:** wake idle workers on admitted work ([32c82e5](https://github.com/superlinked/sie/commit/32c82e5a0a519ea5ffdfc1d0f3bc6e73ade91126))
* **server:** wake idle workers on admitted work ([6dfdaaf](https://github.com/superlinked/sie/commit/6dfdaaf1f128ed4e68cb31ef71d4e836658bd7d5))
* **sglang:** preserve startup-only LoRA capacity ([ae6064c](https://github.com/superlinked/sie/commit/ae6064cb802d4b08e0393cae3a84b2dbfc9352cb))
* **sglang:** release LoRA GPU slots on pinned engine unload ([ebe6fcc](https://github.com/superlinked/sie/commit/ebe6fcc1a5638e332c5b445cbc0eb4c1ef649ef3))
* **sglang:** size GPU memory reservations per model ([104ebf1](https://github.com/superlinked/sie/commit/104ebf101dae4459dede9a83d67175e705551811))
* **sglang:** size memory reservations per model ([b342dc5](https://github.com/superlinked/sie/commit/b342dc55235cef70fe031857e5788e2b0bb3f1be))
* **sidecar:** expose model-group phase durations ([53b2943](https://github.com/superlinked/sie/commit/53b29434f170f54fbda1ddfccc87b5bd24d62f59))
* **sidecar:** expose model-group phase durations ([39b6e68](https://github.com/superlinked/sie/commit/39b6e68527af5dc8a95c66515bdcefe4840a1826))
* **sidecar:** serve long-form audio in its own lane, with per-model batch cost caps ([#628](https://github.com/superlinked/sie/issues/628)) ([422b99f](https://github.com/superlinked/sie/commit/422b99f6ced916e9c4fb9c9e83cf7975d3a9f683))
* **systemone:** keep refusal codes and surface unreadable results ([b1bc9a5](https://github.com/superlinked/sie/commit/b1bc9a527d09399f8404c4da5b8bb40eee25e8f5))
* **systemone:** type-check the score ordering and refusal span code ([b9f4f76](https://github.com/superlinked/sie/commit/b9f4f7675e0e4388c367a8e930e2064d494a9b1d))
* **telemetry:** preserve model-loading Prometheus metric name ([#784](https://github.com/superlinked/sie/issues/784)) ([04f8080](https://github.com/superlinked/sie/commit/04f808008897c0bc6ab22ca69074e718c1eff598))
* **whisper:** restore SDPA attention after word-timestamp requests ([#711](https://github.com/superlinked/sie/issues/711)) ([44b51dc](https://github.com/superlinked/sie/commit/44b51dc9e3298d5845e939d0c655c0e2d048781a))


### Performance Improvements

* **examples:** speed up Laya router training ([b77cb3e](https://github.com/superlinked/sie/commit/b77cb3e729bbe3514854d0b92c1b2cf30dad49c6))
* **models:** raise the Hy-MT2-1.8B KV budget to 32768 tokens ([a573616](https://github.com/superlinked/sie/commit/a573616a093e865eed9223c6cf7fa833824731b7))
* **models:** raise the Hy-MT2-1.8B KV budget to 65536 tokens ([f625df2](https://github.com/superlinked/sie/commit/f625df2353eb3d6962a4654c49a2272393d7bca5))
* **models:** set the Hy-MT2-1.8B KV budget to 32768 tokens ([e8fc8c9](https://github.com/superlinked/sie/commit/e8fc8c99a0e31790ee84d56373332577b22d1942))
* **server:** build GLiNER encoders on the target device ([#863](https://github.com/superlinked/sie/issues/863)) ([4ddaaba](https://github.com/superlinked/sie/commit/4ddaaba309d51b51dee6e15ed69addbce4eac801))

## [0.10.1](https://github.com/superlinked/sie/compare/v0.10.0...v0.10.1) (2026-10-13)


### Features

* add high-resolution Gemma thinking profile ([#677](https://github.com/superlinked/sie/issues/677)) ([e619232](https://github.com/superlinked/sie/commit/e619232d4594ff21da299781b3f67fe05efdec54))
* **api:** opt-in reasoning_content on chat completions via include_reasoning ([#728](https://github.com/superlinked/sie/issues/728)) ([24400df](https://github.com/superlinked/sie/commit/24400dfda0c66d5070162c5bdcdde36ab890994b))
* **config:** let a remote profile declare its own context window ([#730](https://github.com/superlinked/sie/issues/730)) ([530dcde](https://github.com/superlinked/sie/commit/530dcde89dd0a35500a2346308d30c8e708d7688))
* **examples:** add a full-frame Earnings21 URL caller ([#680](https://github.com/superlinked/sie/issues/680)) ([461189b](https://github.com/superlinked/sie/commit/461189b3903d8d87a28b2a7d2e026c4af6309eb3))
* **examples:** add a portable Workflow DEV32 runner ([#671](https://github.com/superlinked/sie/issues/671)) ([5a6180f](https://github.com/superlinked/sie/commit/5a6180f8e3b7c65499a58b4b91f087e19d718b5e))
* **examples:** add image OCR and fixed-page evaluation ([f7ba07f](https://github.com/superlinked/sie/commit/f7ba07fecea1025c78d7ea6cd71543efdeb04159))
* **examples:** add portable Markdown frame runner ([#670](https://github.com/superlinked/sie/issues/670)) ([ca6980f](https://github.com/superlinked/sie/commit/ca6980f31f96a35cc2b9c6bd259699e1fbc7c426))
* **examples:** coding agent with OpenCode, with an agent-loop conformance check ([#727](https://github.com/superlinked/sie/issues/727)) ([d59e8a1](https://github.com/superlinked/sie/commit/d59e8a118417ddf24cc0769c57f97952a4e8234b))
* **examples:** expose workflow32 top-k sampling ([#686](https://github.com/superlinked/sie/issues/686)) ([a23013c](https://github.com/superlinked/sie/commit/a23013c0dd81223bad60768a4f729b59dcfdbd3f))
* **examples:** let the typed-decisions workflow32 runner set temperature ([#679](https://github.com/superlinked/sie/issues/679)) ([415f2f4](https://github.com/superlinked/sie/commit/415f2f4dc04ba0bd0dbd3bd843e7994fe4e12353))
* **models:** claim tool calling on GLM-5.3-Flash ([#726](https://github.com/superlinked/sie/issues/726)) ([3d39f37](https://github.com/superlinked/sie/commit/3d39f3759f0ede2cd4e9bd95ffa55429483d746d))
* **sdk:** default to SIE Serverless when an API key is set and no base URL is given ([#691](https://github.com/superlinked/sie/issues/691)) ([d680237](https://github.com/superlinked/sie/commit/d680237f02c2b67fd9afd91f30b73a29cb18fae0))
* **sdk:** type SIE Relay refusals and attach request metadata to TypeScript errors ([#689](https://github.com/superlinked/sie/issues/689)) ([c571e0a](https://github.com/superlinked/sie/commit/c571e0a75d804cb6d49795a99cd03ea901307a69))
* **server:** add LightOnOCR-3-4B model config ([#666](https://github.com/superlinked/sie/issues/666)) ([51f03ff](https://github.com/superlinked/sie/commit/51f03ff54bdb3e1f2db0c29476b2a18baab35969))
* **server:** cap private reasoning with a per-profile thinking budget on SGLang ([#700](https://github.com/superlinked/sie/issues/700)) ([6c33b38](https://github.com/superlinked/sie/commit/6c33b38a834eafe12235a5a7da9c45d80dbd79e6))
* **server:** report SGLang vision extract prompt and completion tokens per item ([#673](https://github.com/superlinked/sie/issues/673)) ([b0020ff](https://github.com/superlinked/sie/commit/b0020ff7497c3402b1cb395660a11b90b610c4dd))
* **server:** serve LightOnOCR-3-4B on SGLang by default ([#668](https://github.com/superlinked/sie/issues/668)) ([a753964](https://github.com/superlinked/sie/commit/a75396480516a51c9ca84efbd5d78c5e7853c45f))
* **server:** serve the PII redaction composition as superlinked/pii-redact ([#692](https://github.com/superlinked/sie/issues/692)) ([766f799](https://github.com/superlinked/sie/commit/766f7991410dfb4d3e65206fcab93bcf8be20cb9))
* **server:** show json_schema response formats to the model ([#697](https://github.com/superlinked/sie/issues/697)) ([f5eac2b](https://github.com/superlinked/sie/commit/f5eac2b644db8c9a1a548dead8785afc06173668))


### Bug Fixes

* **cluster:** keep a worker lane up while its model is loading ([#659](https://github.com/superlinked/sie/issues/659)) ([f73cce5](https://github.com/superlinked/sie/commit/f73cce5b53f4851a3618e70f65f49db7ad528681)), closes [#293](https://github.com/superlinked/sie/issues/293)
* **examples:** align document-ocr models with their image bundles ([#654](https://github.com/superlinked/sie/issues/654)) ([1fce5b5](https://github.com/superlinked/sie/commit/1fce5b5ad5f04b6c6f1a16c46b79dafb883539a2))
* **examples:** retain server timing headers in Earnings21 evidence ([#690](https://github.com/superlinked/sie/issues/690)) ([1689b17](https://github.com/superlinked/sie/commit/1689b17362f83dbaa2fd346a4db428a8a4dc0134))
* **examples:** support the LightOn photo transcription output limit ([2884f73](https://github.com/superlinked/sie/commit/2884f7333ead1ad2a1a1ba4498562b3ce8de3d40))
* **gateway:** bound and re-estimate provisioning Retry-After, name the caller's model ([#698](https://github.com/superlinked/sie/issues/698)) ([ec068c4](https://github.com/superlinked/sie/commit/ec068c4ac3563e730b1495f48fe4c47c62a97700))
* **gateway:** name the model in cold-start refusals and let the transport set Retry-After ([#688](https://github.com/superlinked/sie/issues/688)) ([ce295a9](https://github.com/superlinked/sie/commit/ce295a970c1357457c5d1150d7d5b5b3abe6a5cd))
* **gliner2:** time a Decide graph again instead of giving its shape up for good ([#723](https://github.com/superlinked/sie/issues/723)) ([46c736d](https://github.com/superlinked/sie/commit/46c736d13d83f50049283ecef888ed2260c1cd1e))
* **helm:** keep the h200 machine profile in collector request telemetry ([#702](https://github.com/superlinked/sie/issues/702)) ([d0a76fa](https://github.com/superlinked/sie/commit/d0a76fa9e8e0f227b78b69f93e2c949507a5cc89))
* **models:** keep json_schema out of the prompt on the Gemma 4 31B screenshot profiles ([#706](https://github.com/superlinked/sie/issues/706)) ([7ec754a](https://github.com/superlinked/sie/commit/7ec754a902283ba371dcacebb7f2f1c3ca0d28ad))
* **models:** leave page-image headroom on the Gemma 4 31B answer-only hi-res profiles ([#694](https://github.com/superlinked/sie/issues/694)) ([c5b0d01](https://github.com/superlinked/sie/commit/c5b0d01ead1037b03995a9e5c05cce387ac2c28a))
* **models:** leave prefill headroom on the Gemma 4 31B hi-res thinking profile ([#681](https://github.com/superlinked/sie/issues/681)) ([7a22500](https://github.com/superlinked/sie/commit/7a225000b693c5824e43c17c16beff0f80bb202c))
* **models:** pin NuNER_Zero-span tokenizer dependency ([#665](https://github.com/superlinked/sie/issues/665)) ([c03a0c7](https://github.com/superlinked/sie/commit/c03a0c7e723c597824361e52811395e311f1b53c))
* **models:** pin the tokenizer of gliner-relex-large-v1.0 ([#715](https://github.com/superlinked/sie/issues/715)) ([aff7ec4](https://github.com/superlinked/sie/commit/aff7ec4f1b9017d6d610d6e8d1a622a09c34dacb))
* **models:** put Qwen3Guard's stream interval on both profiles once ([#687](https://github.com/superlinked/sie/issues/687)) ([9fb03ab](https://github.com/superlinked/sie/commit/9fb03abdb504edd8f61394b0cf5d5d88aefd7c66))
* replace unmaintained YAML parser in Rust services ([#714](https://github.com/superlinked/sie/issues/714)) ([5f6d451](https://github.com/superlinked/sie/commit/5f6d4518e8140cf9cafe0e425027ea13e3af7bfd))
* **sdk:** bring TypeScript encode, score and extract options in line with the Python SDK ([#704](https://github.com/superlinked/sie/issues/704)) ([b76f698](https://github.com/superlinked/sie/commit/b76f69868d8179d9bce5a0ba1318f622bd923243))
* **sdk:** declare the TypeScript SDK Apache-2.0 and read sie_sdk.__version__ from package metadata ([#705](https://github.com/superlinked/sie/issues/705)) ([ab4c996](https://github.com/superlinked/sie/commit/ab4c9962d5c0a411b7832f0b7b50cc8ff8d57566))
* **sdk:** retry once more at the provisioning budget end and attach refusal metadata to capacity errors ([#699](https://github.com/superlinked/sie/issues/699)) ([a796d33](https://github.com/superlinked/sie/commit/a796d332c9477f2241cfcd67d3f4e1de07f3b46f))
* **server:** accept running usage in remote chat streams ([#662](https://github.com/superlinked/sie/issues/662)) ([d8053bd](https://github.com/superlinked/sie/commit/d8053bd4deb3c9c062ce319415d2ce5ee9de1369))
* **server:** accept tool_choice and parallel_tool_calls on the MLX chat path ([#729](https://github.com/superlinked/sie/issues/729)) ([a50706c](https://github.com/superlinked/sie/commit/a50706cb2090d069099bd23599a3c18266d3eaf1))
* **server:** bound GLiFormer decoded text by characters ([#655](https://github.com/superlinked/sie/issues/655)) ([73f888e](https://github.com/superlinked/sie/commit/73f888e149d477a96eaffea6950076100520445e)), closes [#378](https://github.com/superlinked/sie/issues/378)
* **server:** keep upstream names out of remote profile error messages ([#695](https://github.com/superlinked/sie/issues/695)) ([c8c1c85](https://github.com/superlinked/sie/commit/c8c1c85c9004f5ac648e47809970a4b2cb2ceb58))
* **server:** let Gemma 4 think before a grammar on the native generate path ([#682](https://github.com/superlinked/sie/issues/682)) ([0770521](https://github.com/superlinked/sie/commit/0770521c81e5a52dd3a28dc64d11da6fa302d19d))
* **server:** let the IPC socket queue a burst of sidecar stream connects ([#684](https://github.com/superlinked/sie/issues/684)) ([f6e138d](https://github.com/superlinked/sie/commit/f6e138d33663b38fb961b43f929b61c024fe2cbc))
* **server:** release GLiClass CUDA graphs before evicting models ([#657](https://github.com/superlinked/sie/issues/657)) ([50a3817](https://github.com/superlinked/sie/commit/50a3817663e20bd47f50187b59ed321a3517e0ba)), closes [#370](https://github.com/superlinked/sie/issues/370)
* **sidecar:** bound costly request waiting ([#708](https://github.com/superlinked/sie/issues/708)) ([8ec90e1](https://github.com/superlinked/sie/commit/8ec90e1eb487ab61e39abf4350079c3432d40266))
* **sidecar:** bound model-readiness polling ([#731](https://github.com/superlinked/sie/issues/731)) ([c5abbe4](https://github.com/superlinked/sie/commit/c5abbe4f91e11ac6b40c6458259f24ff61ff5284))
* **sidecar:** keep the caller's key order of output_schema and options through to the engine ([#724](https://github.com/superlinked/sie/issues/724)) ([78fa1b4](https://github.com/superlinked/sie/commit/78fa1b485612f63a0ed51d7c8b6fd3b680d570b5)), closes [#722](https://github.com/superlinked/sie/issues/722)


### Performance Improvements

* **gliner2:** CUDA graphs and one pass per batch for GLiNER2.5-Decide ([#721](https://github.com/superlinked/sie/issues/721)) ([dfd25cf](https://github.com/superlinked/sie/commit/dfd25cf2bbea3b56077c97181172f737eaace3ab))
* **laya:** CUDA graphs for small requests, as an opt-in graphs profile ([#718](https://github.com/superlinked/sie/issues/718)) ([ab6c039](https://github.com/superlinked/sie/commit/ab6c039f434a17f876d6b3ef58e92cc98444e600))
* **models:** stream Qwen3Guard-Gen-4B every 16 decode steps ([#683](https://github.com/superlinked/sie/issues/683)) ([b1e3f3d](https://github.com/superlinked/sie/commit/b1e3f3dbced6cd873b2fb5355c9eca17bcff640d))
* **qwen3-reranker:** fused kernels, shared prefixes and CUDA graphs over a cached prefix ([#720](https://github.com/superlinked/sie/issues/720)) ([e3576e7](https://github.com/superlinked/sie/commit/e3576e70fa397b06ae4c962b05962196fd913a86))
* **server:** give each SGLang OCR item its own worker batch ([#675](https://github.com/superlinked/sie/issues/675)) ([6dfce23](https://github.com/superlinked/sie/commit/6dfce239f10ae13e28883dd10ed9573ba2a9a647))
* **server:** give GLiClass batches of up to eight rows a graph of their own size ([#719](https://github.com/superlinked/sie/issues/719)) ([2044b28](https://github.com/superlinked/sie/commit/2044b2813be67016b396276c8e1ea8ff2854ccaf))
* **server:** rebind the LightOnOCR-3 vision patch embedding ([#669](https://github.com/superlinked/sie/issues/669)) ([25a8353](https://github.com/superlinked/sie/commit/25a8353b159db82bfd9b7fd39dea1fb81c4b6383))
* **server:** serve more LightOnOCR-3-4B pages at once with SGLang overlap scheduling ([#676](https://github.com/superlinked/sie/issues/676)) ([b3546f8](https://github.com/superlinked/sie/commit/b3546f8fc50ecbd88c865af55e86c81c0fde605a))
* **server:** use SGLang's fast image processor for GLM-OCR ([#678](https://github.com/superlinked/sie/issues/678)) ([2d2090d](https://github.com/superlinked/sie/commit/2d2090d097a24a39835b8c6844f9b5b7aeb29f3b))
* **sidecar:** hold arrivals while the engine is busy and send them together when its batch returns ([#725](https://github.com/superlinked/sie/issues/725)) ([761a060](https://github.com/superlinked/sie/commit/761a060e0e5ae616f7f81cf9a4805d0565e29485))
* **sidecar:** send engine-batched extract items one per RunBatch, as wide as the adapter dispatches ([#685](https://github.com/superlinked/sie/issues/685)) ([4d13128](https://github.com/superlinked/sie/commit/4d13128adaa85df42fd32d574cd813334a8bc725))

## [0.10.0](https://github.com/superlinked/sie/compare/v0.9.0...v0.10.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* **server:** a LoRA whose PEFT config sets bias to "all" or "lora_only" no longer loads. A profile that declares one still loads its model without that LoRA and logs the refusal. A request that names one gets the same retryable LORA_LOADING response as for any other LoRA that fails to load in the background, and the server log carries the refusal. Retrain or export the LoRA with bias="none".

### Features

* **config:** accept hybrid encode and score routing in a cluster ([#576](https://github.com/superlinked/sie/issues/576)) ([96de71c](https://github.com/superlinked/sie/commit/96de71cd2d2ef977c0003eae8c961567efd904a5)), closes [#415](https://github.com/superlinked/sie/issues/415)
* **config:** refuse a remote profile that names an undefined upstream ([#500](https://github.com/superlinked/sie/issues/500)) ([4977097](https://github.com/superlinked/sie/commit/497709744ce5e827aa89a8191a840c6ea14b65ce))
* **examples:** add bounded agent stage latency trials ([2326f19](https://github.com/superlinked/sie/commit/2326f19b2b9a04670b7d355e72085c4b651c0842))
* **examples:** add custom-entity-types, caller-named entity types against LLMs, Comprehend and spaCy ([#468](https://github.com/superlinked/sie/issues/468)) ([7860d1f](https://github.com/superlinked/sie/commit/7860d1f28e17c899db8f011ae8b4d5ccb76ab8c1))
* **examples:** add reproducible agent stage latency evaluation ([aa20315](https://github.com/superlinked/sie/commit/aa20315ba13ac92221d3fdb348b1183f644114d4))
* **examples:** add reproducible photo transcription study ([#630](https://github.com/superlinked/sie/issues/630)) ([a826a95](https://github.com/superlinked/sie/commit/a826a9554de22dfcd420a7fa20c2dd073342b342))
* **examples:** add structured-output-accuracy, strict structured outputs scored on the Structured Output Benchmark ([#474](https://github.com/superlinked/sie/issues/474)) ([96b7f9b](https://github.com/superlinked/sie/commit/96b7f9b63d9035853851cc901fc2e146e2ad62ba))
* **examples:** compare matched short-verdict guardrails configurations ([#479](https://github.com/superlinked/sie/issues/479)) ([3ebda81](https://github.com/superlinked/sie/commit/3ebda81134cbba29330f826f7b946b8dfca32fe1))
* **examples:** document-to-markdown-olmocr prints the score without the math files ([#459](https://github.com/superlinked/sie/issues/459)) ([37e1380](https://github.com/superlinked/sie/commit/37e13808c412f851f7517247dad0907b0d4185d8))
* **examples:** evaluate ordinary named entity tags ([#629](https://github.com/superlinked/sie/issues/629)) ([4ecec8a](https://github.com/superlinked/sie/commit/4ecec8ad13c6ebb620f88ad74c633ac061a02d88))
* **examples:** rebuild guardrails as a harmful-prompt screening study ([#456](https://github.com/superlinked/sie/issues/456)) ([01e606e](https://github.com/superlinked/sie/commit/01e606e616e09bf59bbcb7c0d6ecc165f222399f))
* **examples:** rebuild image-search on a held-out Amazon Berkeley Objects product catalogue ([#470](https://github.com/superlinked/sie/issues/470)) ([8041b15](https://github.com/superlinked/sie/commit/8041b15b47ec44d92b671fc8f6c6b711bad79312))
* **examples:** rebuild redact on the pre-registered PII coverage run ([#452](https://github.com/superlinked/sie/issues/452)) ([f99850a](https://github.com/superlinked/sie/commit/f99850a7b66905b66977c15af5d189a60e1aa783))
* **examples:** rebuild visual-document-search on the ViDoRe v3 head-to-head ([#472](https://github.com/superlinked/sie/issues/472)) ([832f561](https://github.com/superlinked/sie/commit/832f5612a760c208275bc3541f3e3573e171432c))
* **examples:** replay document-field extraction evidence ([#511](https://github.com/superlinked/sie/issues/511)) ([971f2d4](https://github.com/superlinked/sie/commit/971f2d4f55684ae1d963c19bbb43e8c3399d35aa))
* **examples:** reproduce caller-rule rerank study ([#485](https://github.com/superlinked/sie/issues/485)) ([c5df8f9](https://github.com/superlinked/sie/commit/c5df8f98d2ec3f840a1bf7ed9658d2417ab8365a))
* **examples:** reproduce GLM-OCR receipt and handwriting results ([#486](https://github.com/superlinked/sie/issues/486)) ([ea15097](https://github.com/superlinked/sie/commit/ea150976ef272ba5d3ab9b70778643c5451c9e4e))
* **examples:** reproduce RF100-VL named-object detection ([#487](https://github.com/superlinked/sie/issues/487)) ([56d932e](https://github.com/superlinked/sie/commit/56d932ea60364cdf9e3961945324f4b476d71c92))
* **examples:** reproduce the image retrieval pilot ([#602](https://github.com/superlinked/sie/issues/602)) ([ed79362](https://github.com/superlinked/sie/commit/ed7936255757919b14df3f06a70899c9f6ba1526))
* **gateway:** bridge a lane its transport reports cold ([#592](https://github.com/superlinked/sie/issues/592)) ([b5d6253](https://github.com/superlinked/sie/commit/b5d6253e7fa2625fdf2a3ba8b96aca0b6a8bd920))
* **gateway:** bridge buffered cluster generation refusals ([#547](https://github.com/superlinked/sie/issues/547)) ([6ec8dec](https://github.com/superlinked/sie/commit/6ec8dec33f364dbd05d4662424c77cc4b85ea721))
* **gateway:** bridge cluster extraction and audio refusals ([#549](https://github.com/superlinked/sie/issues/549)) ([b009e9f](https://github.com/superlinked/sie/commit/b009e9f40c62a20a6f3a36ec0e5c5a4db95d1467))
* **gateway:** bridge encode and score under a numerical admission ([#587](https://github.com/superlinked/sie/issues/587)) ([f6e0820](https://github.com/superlinked/sie/commit/f6e0820715f3f3328fd4db9acfddaa25d6c5cfe4)), closes [#415](https://github.com/superlinked/sie/issues/415)
* **gateway:** bridge governed generation to the remote route a policy names ([#607](https://github.com/superlinked/sie/issues/607)) ([e875a65](https://github.com/superlinked/sie/commit/e875a65eda3a02d228498b78467445ed9a34b191))
* **gateway:** carry generation GPU time ([11612e4](https://github.com/superlinked/sie/commit/11612e4e9c6435fc69bc1f55a0c4a49cc5679dca))
* **gateway:** carry sealed generation GPU time ([2a4a3a1](https://github.com/superlinked/sie/commit/2a4a3a1bb47e7ea58860bf6cfeb0384a73077b09))
* **gateway:** carry the fallback reason on every bridged work item ([#567](https://github.com/superlinked/sie/issues/567)) ([8823a89](https://github.com/superlinked/sie/commit/8823a895228fd2611e5957e225ef6321d2823ad2))
* **gateway:** carry the requested model on queued work ([#504](https://github.com/superlinked/sie/issues/504)) ([c98bfbb](https://github.com/superlinked/sie/commit/c98bfbb038dcff59411bcb925d1bf59f70c0ef44))
* **gateway:** coordinate threshold demand with bounded leases ([#554](https://github.com/superlinked/sie/issues/554)) ([6e1424a](https://github.com/superlinked/sie/commit/6e1424a205514be969b385a88a038af07b86d3c7))
* **gateway:** disclose which side served on gateway responses ([#502](https://github.com/superlinked/sie/issues/502)) ([04e6159](https://github.com/superlinked/sie/commit/04e6159e97c058cce1d8915b84acd9c3ab95e4c0))
* **gateway:** enforce remote-forbid with verified worker dispatch ([#546](https://github.com/superlinked/sie/issues/546)) ([19be847](https://github.com/superlinked/sie/commit/19be847b309803ca7c8b7a012670ea946d2ed66b))
* **gateway:** give a 503 serving refusal its own admission outcome ([#493](https://github.com/superlinked/sie/issues/493)) ([39a1aa9](https://github.com/superlinked/sie/commit/39a1aa95289b35f98b2eff2c07f8dd944b254b23))
* **gateway:** let a model access policy admit remote routes ([#591](https://github.com/superlinked/sie/issues/591)) ([7e7050f](https://github.com/superlinked/sie/commit/7e7050fd94a73425071f0a65b320dac8c9b3317a))
* **gateway:** opt in to pre-acceptance remote spill ([#550](https://github.com/superlinked/sie/issues/550)) ([4f3a62e](https://github.com/superlinked/sie/commit/4f3a62efbc7ea05023afa8adf37815447dc9f5d1))
* **gateway:** preserve validated remote routing policies ([#542](https://github.com/superlinked/sie/issues/542)) ([f05efe5](https://github.com/superlinked/sie/commit/f05efe5d994eef41445e120a58fdaf813a31b1a9))
* **gateway:** publish load-only model readiness work ([#541](https://github.com/superlinked/sie/issues/541)) ([bd945d6](https://github.com/superlinked/sie/commit/bd945d6c4ce7c4322e239d94b4fbb55a70debe57))
* **gateway:** restore cluster stream refusals before output ([#548](https://github.com/superlinked/sie/issues/548)) ([0ebc55c](https://github.com/superlinked/sie/commit/0ebc55c087bac5fa1f53b484feec691c415f9911))
* **helm:** add a remote worker pool that alone holds upstream credentials ([#496](https://github.com/superlinked/sie/issues/496)) ([4747581](https://github.com/superlinked/sie/commit/474758105b9f6f9dc265a7b4c4d7bdc3175e19b4))
* **helm:** give sie-config the upstream names the remote lanes define ([#508](https://github.com/superlinked/sie/issues/508)) ([72b48d6](https://github.com/superlinked/sie/commit/72b48d6ef15f2d1ba6555681ea75798fdfab4732))
* **helm:** limit the remote lanes' network access with a NetworkPolicy ([#498](https://github.com/superlinked/sie/issues/498)) ([f81fab3](https://github.com/superlinked/sie/commit/f81fab384a1cfbbb25a7d34ad8a0f3874e8807b3))
* **helm:** mount equivalence evidence into remote lanes ([#577](https://github.com/superlinked/sie/issues/577)) ([738cf38](https://github.com/superlinked/sie/commit/738cf38d7a3a39bfcb559c1620d1754aa9d82841))
* **models:** add a 1120 soft-token image profile for Gemma 4 31B on H100 ([#633](https://github.com/superlinked/sie/issues/633)) ([d97dcf2](https://github.com/superlinked/sie/commit/d97dcf24617493198063222d3fdbc55c03abc57d))
* **models:** add a compact 768-visual-token profile to tomoro-colqwen3-embed-4b ([#469](https://github.com/superlinked/sie/issues/469)) ([92a2a85](https://github.com/superlinked/sie/commit/92a2a85724becb3f1005f5eb5fe913bdb81601e6))
* **models:** add an 8,192-token output Gemma 4 31B hi-res profile ([#635](https://github.com/superlinked/sie/issues/635)) ([b9231ce](https://github.com/superlinked/sie/commit/b9231ced90b35bf0e813ee0d8b23b3a2a561aa08))
* **models:** add Qdrant/splade-ecommerce-esci sparse model ([#631](https://github.com/superlinked/sie/issues/631)) ([842c3b0](https://github.com/superlinked/sie/commit/842c3b0aca7c4e533a1ce225f78e888a03d4ecf5))
* **models:** refresh Qwen3.5-122B candidate ([44047bd](https://github.com/superlinked/sie/commit/44047bd17710ea85ac34dba985a255a28fd80ac3))
* **models:** refresh Qwen3.5-122B candidate ([e72f50f](https://github.com/superlinked/sie/commit/e72f50f4cb160e96313fd782e7b7f352448a90ea))
* **queue:** support load-only work and reply to backend fallback refusals ([#525](https://github.com/superlinked/sie/issues/525)) ([1aa45ce](https://github.com/superlinked/sie/commit/1aa45ce2078e0f4bc589fd63be1ff124e8b09720))
* **remote:** admit exact fresh OpenAI equivalence evidence ([#535](https://github.com/superlinked/sie/issues/535)) ([c6f077f](https://github.com/superlinked/sie/commit/c6f077f58a31a94f72b0e83174adf0b576b00158))
* **remote:** admit fresh matching SIE profile identity ([#540](https://github.com/superlinked/sie/issues/540)) ([98b55ec](https://github.com/superlinked/sie/commit/98b55ec091fa279c5b5a3079eb9dc74e94e8ded9))
* **remote:** bind equivalence evidence to execution identity, not one process ([#572](https://github.com/superlinked/sie/issues/572)) ([21f7c0b](https://github.com/superlinked/sie/commit/21f7c0b7fd5071a1ebcf5c7e74735deab081f962)), closes [#415](https://github.com/superlinked/sie/issues/415)
* **remote:** expose bounded numerical process diagnostics ([#561](https://github.com/superlinked/sie/issues/561)) ([9f966be](https://github.com/superlinked/sie/commit/9f966be23a56554368d5d0370fae7af2a69bf77f))
* **remote:** expose diagnostic numerical process snapshots ([#557](https://github.com/superlinked/sie/issues/557)) ([6113be1](https://github.com/superlinked/sie/commit/6113be1a631cf8d0956fdd3a924fe3c01e1a8101))
* **remote:** measure equivalence through a cluster gateway ([#579](https://github.com/superlinked/sie/issues/579)) ([e964598](https://github.com/superlinked/sie/commit/e96459863c4f4a016acc68040c8d84d51481c11b))
* **remote:** measure the local serving envelope in the equivalence probe ([#588](https://github.com/superlinked/sie/issues/588)) ([43157ba](https://github.com/superlinked/sie/commit/43157baa32af1ebd4f8201ad74897c2e8b4ff219))
* **remote:** re-verify the numerical admission before an admitted item runs ([#586](https://github.com/superlinked/sie/issues/586)) ([66f5635](https://github.com/superlinked/sie/commit/66f5635cee783fd0546151dc9ec0704c76b571bf)), closes [#415](https://github.com/superlinked/sie/issues/415)
* **remote:** report remote admissions in worker health ([#578](https://github.com/superlinked/sie/issues/578)) ([a85c04f](https://github.com/superlinked/sie/commit/a85c04f182439be5130d15e3675e77ef3e42dae3))
* route remote profiles to a dedicated remote worker bundle ([#492](https://github.com/superlinked/sie/issues/492)) ([ab5d4a9](https://github.com/superlinked/sie/commit/ab5d4a9919b1f8a839bf33408313dbf174f53352))
* **routing:** enable shared threshold routing behind cluster opt-in ([#555](https://github.com/superlinked/sie/issues/555)) ([93d5660](https://github.com/superlinked/sie/commit/93d56609724e23657d948a8f34a018f320dd5ae2))
* **sdk:** accept origin-confined configured HTTP clients ([#539](https://github.com/superlinked/sie/issues/539)) ([dea0ca1](https://github.com/superlinked/sie/commit/dea0ca1f771a0ba94729f46c5425da160fffbb0f))
* **sdk:** forbid remote serving and report which side served ([#495](https://github.com/superlinked/sie/issues/495)) ([17ce8b4](https://github.com/superlinked/sie/commit/17ce8b48bab955d351627e1664bcdfa4e9a2bf22))
* **sdk:** pass a target language to recommend ([#611](https://github.com/superlinked/sie/issues/611)) ([47cf609](https://github.com/superlinked/sie/commit/47cf60918ac3ed24f1d16a599706e243e73ba1fe))
* **server:** add a routing block to the model config ([#490](https://github.com/superlinked/sie/issues/490)) ([c02785e](https://github.com/superlinked/sie/commit/c02785e6ed703e4424b8621bdff7bbab22fe3728))
* **server:** add native GLiNER2.5 and Privacy Filter extraction ([#594](https://github.com/superlinked/sie/issues/594)) ([e01ad1e](https://github.com/superlinked/sie/commit/e01ad1e10e551d9f355947fcd9adf978e1a60a25))
* **server:** add native ZeRank 2 scoring ([#596](https://github.com/superlinked/sie/issues/596)) ([be8a688](https://github.com/superlinked/sie/commit/be8a688374d6c097096c93dee1bea814d653061d))
* **server:** add optional cuDNN SDPA startup control ([#650](https://github.com/superlinked/sie/issues/650)) ([8770c72](https://github.com/superlinked/sie/commit/8770c726d96ee8c0a39c1a484d41a9fc530cec1d))
* **server:** add Parakeet-TDT speech-to-text (nvidia/parakeet-tdt-0.6b-v3) ([#608](https://github.com/superlinked/sie/issues/608)) ([7e2a1d3](https://github.com/superlinked/sie/commit/7e2a1d31e48b3cea7560e06b9c40e2eaa3e1aa41))
* **server:** add Qwen3Guard-Gen-4B and Qwen3Guard-Gen-0.6B guard models ([#448](https://github.com/superlinked/sie/issues/448)) ([471189c](https://github.com/superlinked/sie/commit/471189c55c95160378d04d4254cdbd8ead9969d5))
* **server:** add SAM 3 open-vocabulary detection ([#614](https://github.com/superlinked/sie/issues/614)) ([7e7d0f5](https://github.com/superlinked/sie/commit/7e7d0f5adee80d8cc0fad1727d7723ba05c813d3))
* **server:** answer an upstream that cannot serve yet with a retryable 503 ([#494](https://github.com/superlinked/sie/issues/494)) ([ab0217b](https://github.com/superlinked/sie/commit/ab0217b4dbf2ec697eab4f9c29a3d231336737e3))
* **server:** bridge cold single-node generation before output ([#533](https://github.com/superlinked/sie/issues/533)) ([bab928f](https://github.com/superlinked/sie/commit/bab928fd1ba4465b65cd286c5b8ac24507695e35))
* **server:** cap the calls to each upstream and stop calling one that keeps failing ([#506](https://github.com/superlinked/sie/issues/506)) ([1a259cc](https://github.com/superlinked/sie/commit/1a259cc8f05f3a81b27c01b57a19165731ae35cb))
* **server:** collect process-bound numerical fleet evidence ([#556](https://github.com/superlinked/sie/issues/556)) ([7d0f487](https://github.com/superlinked/sie/commit/7d0f48704029ae2df7259a1257ffe3269e85ec99))
* **server:** count hybrid upstream generation with the model's tokenizer ([#620](https://github.com/superlinked/sie/issues/620)) ([2f9c107](https://github.com/superlinked/sie/commit/2f9c107309e8d1d0362aab88d3ef6f5b1c867e03))
* **server:** declare openai upstream endpoints and operator request fields ([#499](https://github.com/superlinked/sie/issues/499)) ([2292823](https://github.com/superlinked/sie/commit/2292823f4139bccb4372adade03b83a48211f921))
* **server:** default gliner-biomed-large-v1.0 to threshold 0.8, chosen on dev data ([#461](https://github.com/superlinked/sie/issues/461)) ([6c13f28](https://github.com/superlinked/sie/commit/6c13f2890f6af3d637770b94d8a86cbc5a3fcac6))
* **server:** disclose which side served and report routing in /v1/models ([#445](https://github.com/superlinked/sie/issues/445)) ([946b6fb](https://github.com/superlinked/sie/commit/946b6fb3e8f8d5e61d47745f06a4662dd2d382df))
* **server:** expose conservative immutable profile identity ([#530](https://github.com/superlinked/sie/issues/530)) ([1c62676](https://github.com/superlinked/sie/commit/1c626766a084e5562cbea0e50b0a98d10ef17f5f))
* **server:** identify flash BGE-M3 profiles with exact library builds ([#575](https://github.com/superlinked/sie/issues/575)) ([de82bad](https://github.com/superlinked/sie/commit/de82badfdc0c701602c909f2caf70c96010b7ffb)), closes [#415](https://github.com/superlinked/sie/issues/415)
* **server:** identify the BERT, cross-encoder and Nomic flash adapters ([#581](https://github.com/superlinked/sie/issues/581)) ([cd3cb91](https://github.com/superlinked/sie/commit/cd3cb9119438e251adce4fba35b7ed7bb341c9d5))
* **server:** load a remote profile without waiting for a local load ([#491](https://github.com/superlinked/sie/issues/491)) ([f53883b](https://github.com/superlinked/sie/commit/f53883ba543375748e015770a9bf42bc3a10be43))
* **server:** measure remote equivalence against local noise ([#531](https://github.com/superlinked/sie/issues/531)) ([e5cc5c6](https://github.com/superlinked/sie/commit/e5cc5c6504eab6b64cb73bb46aed6f02929c2477))
* **server:** preserve onboarded templates for direct remote chat ([#537](https://github.com/superlinked/sie/issues/537)) ([5581a23](https://github.com/superlinked/sie/commit/5581a234de068cd77d28b32d633bcb7db68dbc66))
* **server:** run the remote bundle on transformers 5 so hybrid counting loads transformers-5 tokenizers ([#625](https://github.com/superlinked/sie/issues/625)) ([577f3cf](https://github.com/superlinked/sie/commit/577f3cfa295a9ef1706eaabf1102fdd33ddbb4e1))
* **server:** serve a cold model through its remote profile on a single node ([#503](https://github.com/superlinked/sie/issues/503)) ([3742178](https://github.com/superlinked/sie/commit/374217831db87e94b7cef0d3b54c9ccbdaa43a9c))
* **server:** serve a remote-backed embedding model through an SIE upstream ([#437](https://github.com/superlinked/sie/issues/437)) ([7a56b3c](https://github.com/superlinked/sie/commit/7a56b3c6bbdeb2408f9a4392a567175acd16c93e))
* **server:** serve embeddings and rerank through an openai upstream ([#505](https://github.com/superlinked/sie/issues/505)) ([23cc6df](https://github.com/superlinked/sie/commit/23cc6df2eb6f86d23846459d7fcfa1dc4cec773c))
* **server:** serve native SIE chat through remote profiles ([#523](https://github.com/superlinked/sie/issues/523)) ([d0869f4](https://github.com/superlinked/sie/commit/d0869f443159a9914f009de71bbfeacc964a9309))
* **server:** serve OpenAI upstream chat and raw generation ([#528](https://github.com/superlinked/sie/issues/528)) ([21e2ab3](https://github.com/superlinked/sie/commit/21e2ab316eb82aa6f9b9bbd13087538395b8632d))
* **server:** serve remote chat through queued generation ([#529](https://github.com/superlinked/sie/issues/529)) ([a8bbfa4](https://github.com/superlinked/sie/commit/a8bbfa473b940f627374f4aa54810271fcd39454))
* **server:** serve score, extract and every encode output through an SIE upstream ([#501](https://github.com/superlinked/sie/issues/501)) ([6344850](https://github.com/superlinked/sie/commit/6344850a54ac76fb464b7b2e04ef9c4508245f52))
* **server:** SMVE sparse multi-vector encoding, with smve profiles for TopK models ([#518](https://github.com/superlinked/sie/issues/518)) ([9eeff51](https://github.com/superlinked/sie/commit/9eeff51a9074db7a1fe28a8fdb8b9759a5a675c3))
* **server:** stream generation through a remote SIE upstream ([#514](https://github.com/superlinked/sie/issues/514)) ([d3fa3c1](https://github.com/superlinked/sie/commit/d3fa3c16aa8150747da1fa3b2cd0624ba48a3ebd))
* **server:** support native GLiNER2 entity descriptions ([#605](https://github.com/superlinked/sie/issues/605)) ([461f8dc](https://github.com/superlinked/sie/commit/461f8dc5131b885d72d272406b78abd5d3f26fc4))
* **server:** support native LightOnOCR-3 extraction ([#632](https://github.com/superlinked/sie/issues/632)) ([5e60012](https://github.com/superlinked/sie/commit/5e6001278942d0c65420a0afe53a936947bc4eb5))
* **server:** validate shared remote chat responses ([#513](https://github.com/superlinked/sie/issues/513)) ([42897e9](https://github.com/superlinked/sie/commit/42897e9b4994f86add30173bffe43f0f01b26726))
* **telemetry:** observe cluster remote fallback persistence ([#551](https://github.com/superlinked/sie/issues/551)) ([8e2032b](https://github.com/superlinked/sie/commit/8e2032b3e7018a6926c5a32a38f2ebd3d3e870aa))
* **worker:** add versioned execution authority IPC methods ([#544](https://github.com/superlinked/sie/issues/544)) ([5f832a4](https://github.com/superlinked/sie/commit/5f832a4fab9764b5902a5efa5840670c1c42a0b5))
* **worker:** fence verified dispatch with versioned queues ([#545](https://github.com/superlinked/sie/issues/545)) ([2ba3d6e](https://github.com/superlinked/sie/commit/2ba3d6e3d02894cf4585c6bfb83b8513a1a8c928))


### Bug Fixes

* answer /v1/rerank without usage when the score has none ([#569](https://github.com/superlinked/sie/issues/569)) ([3459946](https://github.com/superlinked/sie/commit/3459946f282c61b73f6b0e1e1f5a0b25a317121b))
* **batcher:** serve long-form audio in its own lane, alternating with clips ([#601](https://github.com/superlinked/sie/issues/601)) ([45b6ffe](https://github.com/superlinked/sie/commit/45b6ffe1b58dd660a17ad0e2e5f9f9f174935b68)), closes [#585](https://github.com/superlinked/sie/issues/585)
* **examples:** align graph evidence with recorded calls ([#510](https://github.com/superlinked/sie/issues/510)) ([ef90dd6](https://github.com/superlinked/sie/commit/ef90dd602978cd7b02fe8820473e83e0f0f88191))
* **examples:** image-search scores SigLIP so400m-384, the model superlinked.com/image-search sells ([#476](https://github.com/superlinked/sie/issues/476)) ([395366c](https://github.com/superlinked/sie/commit/395366cd58d0c14eddfd59c84daec438acb5d8c8))
* **examples:** keep journal replay outside latency timing ([10564f8](https://github.com/superlinked/sie/commit/10564f8896407b390f9323f82ddc60160d1b99f2))
* **examples:** redact credentials in reply keys ([b57c033](https://github.com/superlinked/sie/commit/b57c0333b4b5e2068c6bf1dfbf81cba533ffd8ad))
* **examples:** reject malformed latency reply members ([e068b1d](https://github.com/superlinked/sie/commit/e068b1d8fa779c91fe69776389b4dd95415b8b95))
* **examples:** rerun and grade document-field extraction with the measured recipe ([#622](https://github.com/superlinked/sie/issues/622)) ([557f856](https://github.com/superlinked/sie/commit/557f8560d702c9ee00fddfa4ba2291cc91c106c0))
* **examples:** retain owned replies in timed event capture ([ab247dc](https://github.com/superlinked/sie/commit/ab247dc2979b19317e934d08a543e78a13228b4a))
* **examples:** scope OCR quality claims and support self-hosting ([#483](https://github.com/superlinked/sie/issues/483)) ([6cccc04](https://github.com/superlinked/sie/commit/6cccc04de9c6b78d3217854ad2377de36c0ffbd2))
* **examples:** sync latency outputs and retain deadline reasons ([c4a9274](https://github.com/superlinked/sie/commit/c4a927498abab822acb947f586d1187769374f89))
* **examples:** validate latency trial execution evidence ([c4e94a3](https://github.com/superlinked/sie/commit/c4e94a3639673b19bf991658ec81bf80a2b7da4b))
* **gateway:** answer a queued generation INPUT_TOO_LONG with 400 ([#497](https://github.com/superlinked/sie/issues/497)) ([0cb086d](https://github.com/superlinked/sie/commit/0cb086ddca0427b935524bc6a692fd8cbd3b9bff))
* **gateway:** derive a failed bridge's fallback error as the single server does ([#580](https://github.com/superlinked/sie/issues/580)) ([70b3181](https://github.com/superlinked/sie/commit/70b318162b452c48b6cc3f805e9dc3113386ce44))
* **gateway:** dispatch a forbid request normally when its model has no remote route ([#564](https://github.com/superlinked/sie/issues/564)) ([2600ded](https://github.com/superlinked/sie/commit/2600ded6831918106bdaa94936b243782c81be04))
* **gateway:** keep a hidden remote profile out of the model listing ([#598](https://github.com/superlinked/sie/issues/598)) ([7a43250](https://github.com/superlinked/sie/commit/7a43250ddc1a5541fe1024a2ab11063979273f66))
* **gateway:** keep json_schema property order through to the worker ([#455](https://github.com/superlinked/sie/issues/455)) ([571f45b](https://github.com/superlinked/sie/commit/571f45bf5c49caf85d7780c4b224c2c5b5b33173))
* **gateway:** keep requests for undeclared outputs off numerical bridges ([#597](https://github.com/superlinked/sie/issues/597)) ([b6f1702](https://github.com/superlinked/sie/commit/b6f17028156b30096cade2bb36bdd8455ff681f1))
* **helm:** require pytorch for remote lanes ([2e1aef2](https://github.com/superlinked/sie/commit/2e1aef270914c849c0c93221286a0afce1bf61a9))
* **helm:** require pytorch for remote lanes ([1545d61](https://github.com/superlinked/sie/commit/1545d6118ce8a1fd2226a6efed7d358fb1c97bc8))
* match identifier patterns against the whole value ([#568](https://github.com/superlinked/sie/issues/568)) ([6e5ce3d](https://github.com/superlinked/sie/commit/6e5ce3d5dc6e11bfd48f06d11bf16be8d72c3ce2))
* **models:** pin GLiNER v2.5 tokenizer dependencies ([#634](https://github.com/superlinked/sie/issues/634)) ([a52cdbb](https://github.com/superlinked/sie/commit/a52cdbb0b5bd2a14042b441df6e6e5e867f2c944))
* **models:** raise the Hy-MT2-1.8B output cap to 1024 tokens ([#610](https://github.com/superlinked/sie/issues/610)) ([e831d4d](https://github.com/superlinked/sie/commit/e831d4d89d733453168f951208472f872c731a99))
* **models:** validate Qwen runtime defaults ([8fae464](https://github.com/superlinked/sie/commit/8fae464d16cdc138efffcd0f1a22e201a2bffa7b))
* **parakeet:** decode long audio in pieces cut at pauses ([#624](https://github.com/superlinked/sie/issues/624)) ([4d0e3c6](https://github.com/superlinked/sie/commit/4d0e3c6a0680f73db99fea1a9769562bbd367e6f))
* **queue:** answer a remote profile's upstream refusal at once with its wait ([#570](https://github.com/superlinked/sie/issues/570)) ([22aa825](https://github.com/superlinked/sie/commit/22aa8250d41a67cbb14077e27f75a1ce1dc3b57a))
* **remote:** bind profile identity to observed hardware and BLAS ([#536](https://github.com/superlinked/sie/issues/536)) ([89640b0](https://github.com/superlinked/sie/commit/89640b0f6ae2c9e90d96d1baf7462b60726e5121))
* **remote:** bound configuration waits and settle grammar refusals ([#558](https://github.com/superlinked/sie/issues/558)) ([b6bbf38](https://github.com/superlinked/sie/commit/b6bbf38d1e539e470430d573e71d16309bd0eabb))
* **remote:** carry admitted numerical work on its own subject ([#589](https://github.com/superlinked/sie/issues/589)) ([6d4d74b](https://github.com/superlinked/sie/commit/6d4d74b13fcbaa25df39a0df4e2895a51740517f))
* **remote:** keep instructions and unadmitted plans off numerical bridges ([#600](https://github.com/superlinked/sie/issues/600)) ([ab016b1](https://github.com/superlinked/sie/commit/ab016b13b4417baabf6964c745eedfda3b52ad0f))
* **remote:** name both identities when SIE identity admission refuses a mismatch ([#563](https://github.com/superlinked/sie/issues/563)) ([52c6c6d](https://github.com/superlinked/sie/commit/52c6c6d8d7843a412be9fc005f9f6b7ce9d2c50d))
* **sdk:** preserve HTTP retry hints in terminal server errors ([#560](https://github.com/superlinked/sie/issues/560)) ([7264193](https://github.com/superlinked/sie/commit/72641933c2d822ec2f38ea4c398bc08eeb3e3be3))
* **sdk:** serialize encode query roles in nested options ([#617](https://github.com/superlinked/sie/issues/617)) ([812962d](https://github.com/superlinked/sie/commit/812962d5a6ad22e7d5f08f75b1ab719789503ce4))
* **server:** apply default_instruction in the remaining flash embedders ([#623](https://github.com/superlinked/sie/issues/623)) ([07983db](https://github.com/superlinked/sie/commit/07983dbfe60812533468989318f7bcbaf726f5d1))
* **server:** apply default_instruction to qwen2_flash queries ([#621](https://github.com/superlinked/sie/issues/621)) ([db4c0a8](https://github.com/superlinked/sie/commit/db4c0a86d90e30b21a008dadfe9cd52fcbd043aa))
* **server:** classify all of a long text with GLiNER2, not only its first 512 words ([#449](https://github.com/superlinked/sie/issues/449)) ([82cbf2e](https://github.com/superlinked/sie/commit/82cbf2ec7f5c757e18e95eba50595c4d5f5806ef))
* **server:** convert queued tool-call arguments by the declared schema ([#609](https://github.com/superlinked/sie/issues/609)) ([5f00470](https://github.com/superlinked/sie/commit/5f0047091c907a92e43e3bfd764fd3d455c5793f))
* **server:** default grammar-constrained generation to greedy sampling ([#453](https://github.com/superlinked/sie/issues/453)) ([b1c8887](https://github.com/superlinked/sie/commit/b1c88878833fbb0367660302520e71657fbdfcd5))
* **server:** exit on SIGTERM after starting the drain ([#637](https://github.com/superlinked/sie/issues/637)) ([ecb957d](https://github.com/superlinked/sie/commit/ecb957db6f4503ac7e777be74c4b3a9a50e8a260))
* **server:** give background identity refreshes their own budget ([#618](https://github.com/superlinked/sie/issues/618)) ([c998453](https://github.com/superlinked/sie/commit/c99845360eab0f7f11dbe5a67966dda3de081ecf))
* **server:** honor explicitly selected default profiles ([#534](https://github.com/superlinked/sie/issues/534)) ([87a0759](https://github.com/superlinked/sie/commit/87a0759434d97a6f4316916652e49e71132c150b))
* **server:** ignore optional triton type imports ([10cac53](https://github.com/superlinked/sie/commit/10cac53729f760f0619f01cf440cbaf74e8fbab7))
* **server:** ignore optional triton type imports ([f9ab207](https://github.com/superlinked/sie/commit/f9ab2079389ba3f6f8df63e5714d7abfbb3a3e6f))
* **server:** let GLiNER checkpoints on byte-level BPE encoders read split words ([#460](https://github.com/superlinked/sie/issues/460)) ([d214552](https://github.com/superlinked/sie/commit/d214552a699dfd591ead7557e48157ea0bd42253))
* **server:** meter ColQwen3 text from processed inputs ([#509](https://github.com/superlinked/sie/issues/509)) ([d787725](https://github.com/superlinked/sie/commit/d787725f825b451e650799c8fb8c515fea46bbd2))
* **server:** pin GLiFormer decoding probe to float32 ([#562](https://github.com/superlinked/sie/issues/562)) ([df09d4b](https://github.com/superlinked/sie/commit/df09d4b7c94de438e58cc44fa0e325e12cac2288))
* **server:** read long documents whole in GLiNER extract ([#451](https://github.com/superlinked/sie/issues/451)) ([2f97d02](https://github.com/superlinked/sie/commit/2f97d022440f61403efea9badc97c55a16bb45ce))
* **server:** refuse LoRAs that train biases ([#583](https://github.com/superlinked/sie/issues/583)) ([dcfdf51](https://github.com/superlinked/sie/commit/dcfdf51e695be990f0abed5b006c8ec47ab544b9))
* **server:** refuse remote generation before streaming headers ([#532](https://github.com/superlinked/sie/issues/532)) ([9719ae1](https://github.com/superlinked/sie/commit/9719ae16413d59117de55bdd72d125f5ea7d0153))
* **server:** reject a config delta per model instead of stalling its bundle ([#489](https://github.com/superlinked/sie/issues/489)) ([81cc427](https://github.com/superlinked/sie/commit/81cc42789544bbc3700769771b7d409c4228b846))
* **server:** reject incomplete GLiNER2 extraction items ([#552](https://github.com/superlinked/sie/issues/552)) ([689e4d8](https://github.com/superlinked/sie/commit/689e4d808cbd66008500da8f58d8fa6e71510b8f))
* **server:** report GLiNER2 caller errors as invalid input ([#526](https://github.com/superlinked/sie/issues/526)) ([96066a3](https://github.com/superlinked/sie/commit/96066a311fd991ed32b57ece62fb92b09ae47ea1))
* **server:** report NLI zero-shot extract usage and enforce the extract label limit on the queue path ([#447](https://github.com/superlinked/sie/issues/447)) ([2cf3d89](https://github.com/superlinked/sie/commit/2cf3d89382955f1b2cf592662de93cb332303f47))
* **server:** score a lone GLiClass label on its own in single-label mode ([#616](https://github.com/superlinked/sie/issues/616)) ([45c3fee](https://github.com/superlinked/sie/commit/45c3fee8a4d649e987e93b0c899f947e10393b61))
* **server:** score NLI zero-shot labels like the transformers pipeline ([#615](https://github.com/superlinked/sie/issues/615)) ([d134ab2](https://github.com/superlinked/sie/commit/d134ab29815d092d7773b375a9cc5d7be180a3a0))
* **server:** score Qwen3 text rerankers in float32 so top candidates stop tying ([#440](https://github.com/superlinked/sie/issues/440)) ([8de63e3](https://github.com/superlinked/sie/commit/8de63e3f3e7719b4152fe7babfb8a1733277fd4f))
* **server:** size NLI zero-shot extract batches by the rows each item runs ([#465](https://github.com/superlinked/sie/issues/465)) ([57a9856](https://github.com/superlinked/sie/commit/57a98562cba9d1b9f54fab79f14e5654f35a2402))
* **server:** skip remote profiles a worker refuses in pool isolation ([#627](https://github.com/superlinked/sie/issues/627)) ([cb79fc1](https://github.com/superlinked/sie/commit/cb79fc1eafff8d7ffc51d6ade190b05c4422c0ef))
* **server:** suppress private chat reasoning logprobs independently of thinking policy ([#527](https://github.com/superlinked/sie/issues/527)) ([d9d63dc](https://github.com/superlinked/sie/commit/d9d63dcca3c900cb7a49bd832eca1c287587a5bf))
* **sglang:** bound JSON number digits in XGrammar json_schema grammars ([#467](https://github.com/superlinked/sie/issues/467)) ([7f3666d](https://github.com/superlinked/sie/commit/7f3666dd785a215274eb2569f3a9aee9a4826a00))
* validate remote routing before configuration writes ([#512](https://github.com/superlinked/sie/issues/512)) ([cb95d4a](https://github.com/superlinked/sie/commit/cb95d4ac753492d5d854cdcc6a61ab995e207948))
* **whisper:** transcribe long-form audio one recording per pipeline call ([#582](https://github.com/superlinked/sie/issues/582)) ([8bdaeba](https://github.com/superlinked/sie/commit/8bdaebac7e7480c19d5254e8b5161f5293e9a745)), closes [#574](https://github.com/superlinked/sie/issues/574)
* **worker:** enforce live configuration authority through execution ([#543](https://github.com/superlinked/sie/issues/543)) ([f6c530c](https://github.com/superlinked/sie/commit/f6c530cf9cce813d052deca316b4a1e439514f77))


### Performance Improvements

* **colbert:** tokenize a ModernColBERT batch in one call and pack it on the host ([#646](https://github.com/superlinked/sie/issues/646)) ([e15d014](https://github.com/superlinked/sie/commit/e15d0149d611e1a5f5f1d877ddac57ebecbbcddf))
* **gliner:** run 32 rows per forward pass instead of gliner's default 8 ([#638](https://github.com/superlinked/sie/issues/638)) ([e7622c3](https://github.com/superlinked/sie/commit/e7622c3d314e8c104fc73dccf40c728ab9ac9718))
* **gliner:** turn the adaptive batching controller off on the GLiNER profiles ([#648](https://github.com/superlinked/sie/issues/648)) ([cfaafe3](https://github.com/superlinked/sie/commit/cfaafe356bca2f7c320e53aa834651e48bea04f8))
* **models:** add a 16-request CUDA-graph H100 profile for Qwen3.8-27B-FP8 ([#454](https://github.com/superlinked/sie/issues/454)) ([409fee6](https://github.com/superlinked/sie/commit/409fee6709ed1b55cc9cdcfa886d6c7a37a88cac))
* **models:** compile compact JSON grammars on every Qwen3.6-35B-A3B profile ([#636](https://github.com/superlinked/sie/issues/636)) ([d8f58cb](https://github.com/superlinked/sie/commit/d8f58cb85dbe69564b2ba0ebf8718dd7dd955eba))
* **models:** compile compact, digit-bounded JSON grammars on the Gemma 4 31B hi-res profiles ([#641](https://github.com/superlinked/sie/issues/641)) ([a8eb93d](https://github.com/superlinked/sie/commit/a8eb93d9d7ee2a910f3256e6486454d897a81f24))
* **models:** enable decode CUDA graphs on the Qwen3.8-27B-FP8 bare route and overlap the batch lane ([#640](https://github.com/superlinked/sie/issues/640)) ([0f0d691](https://github.com/superlinked/sie/commit/0f0d691beae91d6177b660e3b6d68f67f7383556))
* **models:** read a single Qwen3.8-27B-FP8 page image at 3.2 megapixels and compile compact JSON grammars ([#466](https://github.com/superlinked/sie/issues/466)) ([329df87](https://github.com/superlinked/sie/commit/329df878acd18ffdd5ca3decba5605a619c16840))
* **models:** serve Qwen3.6-35B-A3B default on the CUDA 13 engine with CUDA graphs ([#639](https://github.com/superlinked/sie/issues/639)) ([2f7fcbd](https://github.com/superlinked/sie/commit/2f7fcbda0e2d86703bcfe5a844d580e7992ee571))
* **qwen3-embedding:** fuse the 8B's elementwise layer work into exact Triton kernels ([#645](https://github.com/superlinked/sie/issues/645)) ([6949a8b](https://github.com/superlinked/sie/commit/6949a8b935c1f29950b4dd6b0f333cc224298e54))
* **qwen3-embedding:** keep up to four Qwen3-Embedding-4B batches in flight to SGLang ([#647](https://github.com/superlinked/sie/issues/647)) ([99140a4](https://github.com/superlinked/sie/commit/99140a475308de3199e3aba8302b3fcfa7fa3b00))
* **sam3:** skip the unused mask decoder, encode images one at a time and cache label encodings ([#643](https://github.com/superlinked/sie/issues/643)) ([06bc893](https://github.com/superlinked/sie/commit/06bc893a256775d694cbcc4c38cb54fc20f1ac40))
* **server:** run SGLang OCR batches concurrently instead of one at a time ([#462](https://github.com/superlinked/sie/issues/462)) ([dce7611](https://github.com/superlinked/sie/commit/dce7611654a3bd25b76405dbdb0415c8ec92cd40))
* **server:** serve OWLv2 with the fast image processor and shrink oversized photos ([#473](https://github.com/superlinked/sie/issues/473)) ([b01062d](https://github.com/superlinked/sie/commit/b01062d8c3566dfb27d6e00ce9291d713a842d43))
* **sparse:** pool before the sparse activation and keep doc-v3 batches at full size ([#642](https://github.com/superlinked/sie/issues/642)) ([9075c1f](https://github.com/superlinked/sie/commit/9075c1f6373f0f728ebb205b4f94d339ec8dfb09))

## [0.9.0](https://github.com/superlinked/sie/compare/v0.8.3...v0.9.0) (2026-09-30)


### ⚠ BREAKING CHANGES

* **helm:** nats.auth.enabled defaults to true. Upgrading restarts NATS and rolls sie-config, the gateway, and the workers; pods that have not rolled yet are refused until they do, and memory-backed queued work is lost as on any NATS restart. To avoid the gap, upgrade once with nats.auth.allowAnonymous=true, then again without it. helm upgrade --reuse-values now fails the render because the reused NATS values lack the server wiring; use --reset-then-reuse-values or -f. With an external NATS server (nats.install=false), set nats.auth.existingSecrets.{config,gateway,worker} and create the users, or set nats.auth.enabled=false. nats-box and the NATS helm test pod are disabled by default. Credentials embedded in SIE_NATS_URL are not used.
* **helm:** values-aws.yaml, values-gke.yaml, and values-aks.yaml no longer enable the gateway Ingress, so a plain upgrade with them removes the existing host-less, TLS-less Ingress. A gateway Ingress now renders only with gateway auth (gateway.auth.mode=static with gateway.auth.tokenSecretName), the oauth2-proxy edge on ingress-nginx, or ingress.allowUnauthenticated=true, and only with TLS or ingress.allowPlaintext=true; set both opt-ins to keep the previous catch-all Ingress. A LoadBalancer or NodePort gateway Service needs gateway auth or gateway.service.allowUnauthenticated=true. POST /v1/pools now rejects a warm floor above SIE_GATEWAY_POOL_MAX_MINIMUM_WORKER_COUNT (default 4) or a TTL above SIE_GATEWAY_POOL_MAX_TTL_S (default 3600) with 400, a pool beyond SIE_GATEWAY_MAX_POOLS (default 64) or named default with 403. The Python and TypeScript SDKs now send SIE_API_KEY when no API key is passed and the base URL has the same origin as SIE_BASE_URL; pass an empty API key to opt out.
* **config:** the gateway no longer receives the sie-config admin token, so with gateway auth enabled its admin routes (POST, PUT and DELETE under /v1/pools, /v1/admin and /v1/configs) answer 403 until gateway.auth.adminTokenSecretName is set. sie-config, gateway and worker sidecar images older than this chart do not work with the split tokens.

### Features

* **examples:** add document-to-markdown-olmocr, LightOnOCR-2-1B on all of olmOCR-Bench ([#441](https://github.com/superlinked/sie/issues/441)) ([934a2a6](https://github.com/superlinked/sie/commit/934a2a6fdf4d36b41d8bfb8aaf001ec869e5ed31))
* **examples:** add support-assistant-policy, the /chat support-rules run ([#438](https://github.com/superlinked/sie/issues/438)) ([533ed0f](https://github.com/superlinked/sie/commit/533ed0f28da12f5648a272df616131b42641bd57))
* **generation:** report prefix-cache hits as usage.prompt_tokens_details.cached_tokens ([#386](https://github.com/superlinked/sie/issues/386)) ([c125504](https://github.com/superlinked/sie/commit/c12550414a1da8b78e4b883487f1f42c7b0dc6f9))
* **helm:** authenticate every NATS connection with per-component users ([#421](https://github.com/superlinked/sie/issues/421)) ([60f30ab](https://github.com/superlinked/sie/commit/60f30ab4a6f11c95a65d0f016e7c3840bd08e823))
* **models:** add tencent/Hy-MT2-1.8B ([#360](https://github.com/superlinked/sie/issues/360)) ([08c111f](https://github.com/superlinked/sie/commit/08c111ff91dad7ea6a4f070396155d4f06270f79))
* **models:** add thinking profiles for Qwen3.8-27B-FP8 ([#383](https://github.com/superlinked/sie/issues/383)) ([ad87d96](https://github.com/superlinked/sie/commit/ad87d963f57a738df7ff37da9e8f69ed8b5e8bc3))
* **score:** report the caller's content tokens separately from the reranker prompt template ([#442](https://github.com/superlinked/sie/issues/442)) ([b17a906](https://github.com/superlinked/sie/commit/b17a90664588fd48c2f8f50168b32e60c314da78))
* **server:** add operator-defined upstreams with credential and egress controls ([#431](https://github.com/superlinked/sie/issues/431)) ([fe22241](https://github.com/superlinked/sie/commit/fe22241111ea334d9caa4aa22040c817472db4d4))
* **server:** serve GLiClass multilang-ultra and the layer-wise v1.0 checkpoints ([#420](https://github.com/superlinked/sie/issues/420)) ([5699f3e](https://github.com/superlinked/sie/commit/5699f3eedc35780891f836dc5c791f6caa388957))
* **server:** serve TopK-Embed-V1 multi-vector models (0.8B and 2B) ([#417](https://github.com/superlinked/sie/issues/417)) ([36c6129](https://github.com/superlinked/sie/commit/36c612915a4ce51c1baa2207cde0663b76744502))


### Bug Fixes

* align deadline dashboards and workspace resolver contracts ([#412](https://github.com/superlinked/sie/issues/412)) ([a0805c3](https://github.com/superlinked/sie/commit/a0805c3fdc5aa3c40bb3cd721931b010076f8da6))
* **config:** give gateways and worker sidecars a read-only sie-config token ([#418](https://github.com/superlinked/sie/issues/418)) ([ef3eb69](https://github.com/superlinked/sie/commit/ef3eb69b331432cdb0411d8d643441508e2eda24))
* **config:** validate model config writes against the worker schema and support chart rollback ([#392](https://github.com/superlinked/sie/issues/392)) ([296998f](https://github.com/superlinked/sie/commit/296998f630f252a991a30e12c4fc048482afb6f8))
* **gateway:** carry request deadlines to workers and bound direct generation ([#401](https://github.com/superlinked/sie/issues/401)) ([8ec3b7e](https://github.com/superlinked/sie/commit/8ec3b7ec4245b95540fc2d0a72df1110d5b475ad))
* **gateway:** distinguish request body read failures from size limits ([#385](https://github.com/superlinked/sie/issues/385)) ([d7e0ffa](https://github.com/superlinked/sie/commit/d7e0ffac9116864127d865e03249802ed4e95fba))
* **gateway:** fence configuration exports against concurrent updates ([#387](https://github.com/superlinked/sie/issues/387)) ([1b83d3e](https://github.com/superlinked/sie/commit/1b83d3e06cf4762cf27c006bc9bef51dab1673bb))
* **gateway:** keep other bundle models routable while workers predate a new adapter ([#419](https://github.com/superlinked/sie/issues/419)) ([a6eb6bb](https://github.com/superlinked/sie/commit/a6eb6bbcf02d1a43772a0d12cc2b5dd306f9795c))
* **generation:** verify strict structured output and serve grammars on grammar-safe profiles ([#399](https://github.com/superlinked/sie/issues/399)) ([5e2ae50](https://github.com/superlinked/sie/commit/5e2ae504b031f6d4182c5e731fbb115881a9e110))
* **helm:** generate the sie-config admin token and gate gateway readiness ([#396](https://github.com/superlinked/sie/issues/396)) ([7060f20](https://github.com/superlinked/sie/commit/7060f20c6e3a3df727800ba3caa1101dc61c0493))
* **helm:** require authenticated, TLS-protected gateway exposure and bound the pool API ([#393](https://github.com/superlinked/sie/issues/393)) ([bc2e66a](https://github.com/superlinked/sie/commit/bc2e66a2aad6083dd74a3a862d32a7cc15e4f5bb))
* **integrations:** send explicit item ids so rerankers map scores back ([#410](https://github.com/superlinked/sie/issues/410)) ([c07db06](https://github.com/superlinked/sie/commit/c07db0638d51b68e86154682660ec43320421efe))
* keep out-of-range timeouts from panicking the gateway and sidecar ([#411](https://github.com/superlinked/sie/issues/411)) ([658d1d4](https://github.com/superlinked/sie/commit/658d1d464618d8aefd88fee54b53f0b4ef31f24a))
* **models:** serve Iso-ModernColBERT with its PyLate recipe ([#436](https://github.com/superlinked/sie/issues/436)) ([422232f](https://github.com/superlinked/sie/commit/422232f178463719ea8bb97cf6465c75feb13c6b))
* preserve trace context across local ingest handoffs ([#405](https://github.com/superlinked/sie/issues/405)) ([1e12c2d](https://github.com/superlinked/sie/commit/1e12c2dd579ca556f02e5e91d675182deb5f9776))
* **runtime:** preserve model retries and parked shutdown settlement ([#408](https://github.com/superlinked/sie/issues/408)) ([7d70326](https://github.com/superlinked/sie/commit/7d70326d287e5cc4121030c88a2c513d7e91d6c1))
* **runtime:** recover MLX exits and isolate invalid model configs ([#413](https://github.com/superlinked/sie/issues/413)) ([51699dc](https://github.com/superlinked/sie/commit/51699dcf8683b547726b8d477466fa87e9c8cb6b))
* **sdk:** retry only requests that never reached the server ([#400](https://github.com/superlinked/sie/issues/400)) ([0860d41](https://github.com/superlinked/sie/commit/0860d417ed6097eea4a608fdda6fb2b2b7a405eb))
* **server:** fail only the over-long GLiClass item under overflow_policy error ([#429](https://github.com/superlinked/sie/issues/429)) ([0db8a34](https://github.com/superlinked/sie/commit/0db8a34936f27fab30cb5f2e15abc765dc6782ba))
* **server:** keep loaded models serving while another model loads or is evicted ([#398](https://github.com/superlinked/sie/issues/398)) ([88ee59a](https://github.com/superlinked/sie/commit/88ee59aac10006d1aa658bdf256fa03abf959d49))
* **server:** pause GLiClass graph recording after an out-of-memory first replay ([#434](https://github.com/superlinked/sie/issues/434)) ([1f5426d](https://github.com/superlinked/sie/commit/1f5426d72d95c8f5ab0633d1e3dba2563bfe58c1))
* **server:** refuse GLiClass items whose labels leave no room for the document ([#427](https://github.com/superlinked/sie/issues/427)) ([b5778bd](https://github.com/superlinked/sie/commit/b5778bd2fcb3facd7cecad2d27f0fdb3fad0d597))
* **server:** reject token ids and apply model profiles on /v1/embeddings ([#395](https://github.com/superlinked/sie/issues/395)) ([078c6e5](https://github.com/superlinked/sie/commit/078c6e5d3f1b7b28544d8434ab600ab60106837a))
* **server:** retry transient model-load failures and reload exited engines ([#394](https://github.com/superlinked/sie/issues/394)) ([8767c81](https://github.com/superlinked/sie/commit/8767c819e41cce74145a5ca4b96a31a0ffe3ae32))
* **server:** send float16 multivectors to the sidecar as bytes ([#416](https://github.com/superlinked/sie/issues/416)) ([7ee9f75](https://github.com/superlinked/sie/commit/7ee9f75ef54abdf151ab125615ca015b03168d83))
* **telemetry:** count sidecar barrier NAKs of unsupported models as model_unsupported ([#432](https://github.com/superlinked/sie/issues/432)) ([a009826](https://github.com/superlinked/sie/commit/a009826ccaf8dc6e57c1c7403efa411eb8502426))
* **telemetry:** preserve long finite lifecycle durations ([#407](https://github.com/superlinked/sie/issues/407)) ([0edcfb3](https://github.com/superlinked/sie/commit/0edcfb373eaa543162265e730617e87b8a7ee930))
* **telemetry:** preserve safe per-request batch timing ([#402](https://github.com/superlinked/sie/issues/402)) ([f0cb865](https://github.com/superlinked/sie/commit/f0cb8652084390d0775a9315e8a1b41b1141e9af))
* **telemetry:** raise the sidecar NATS series budget for the deadline reason ([#428](https://github.com/superlinked/sie/issues/428)) ([db02e21](https://github.com/superlinked/sie/commit/db02e2196760129607ec25265a2303499ae0f2af))
* **telemetry:** rebuild remote metric scalar attributes ([#406](https://github.com/superlinked/sie/issues/406)) ([91079ac](https://github.com/superlinked/sie/commit/91079ac30c45f7b57e085b5af60b165d74847e5e))
* **telemetry:** record failures and streamed response lifecycle ([#404](https://github.com/superlinked/sie/issues/404)) ([e4e7ec0](https://github.com/superlinked/sie/commit/e4e7ec0b4a422329c43b098bf91703315a20f940))
* **telemetry:** validate exported log resource and completion fields ([#409](https://github.com/superlinked/sie/issues/409)) ([ed0ad32](https://github.com/superlinked/sie/commit/ed0ad32c0eb6d1c75f6eae36940b40331c269da9))


### Performance Improvements

* **models:** load five more DeBERTa-v3 GLiClass models with bucketed CUDA graphs ([#422](https://github.com/superlinked/sie/issues/422)) ([aa9b323](https://github.com/superlinked/sie/commit/aa9b3230142fe7691e5e9325c77e2d3d1f807581))
* **models:** raise GLiClass windows to the reference 1,024 tokens ([#425](https://github.com/superlinked/sie/issues/425)) ([7c89f6b](https://github.com/superlinked/sie/commit/7c89f6ba26a56d95031bb13e4a86425fa5b0074b))
* **models:** serve MADLAD from its bfloat16 CTranslate2 artifact ([#433](https://github.com/superlinked/sie/issues/433)) ([7256a68](https://github.com/superlinked/sie/commit/7256a687e3bca40b350f81928eed51bb6ad15088))
* **server:** bound GLiClass CUDA graph keys so mixed traffic keeps replaying ([#389](https://github.com/superlinked/sie/issues/389)) ([5c50c33](https://github.com/superlinked/sie/commit/5c50c33089cf6b38bb0b8414895c3206647ff706))
* **server:** fuse the ModernBERT flash RoPE for models as accurate against float32 ([#424](https://github.com/superlinked/sie/issues/424)) ([f18d6d5](https://github.com/superlinked/sie/commit/f18d6d5e1abf62d01ee1e929d31050907a4f5022))
* **server:** replay ModernBERT flash forwards as CUDA graphs ([#423](https://github.com/superlinked/sie/issues/423)) ([4c4c3a2](https://github.com/superlinked/sie/commit/4c4c3a21eb079b56aea7623c2bc50cab80b4c3d2))
* **server:** run GLiClass ModernBERT encoders through the flash-attention varlen stack ([#414](https://github.com/superlinked/sie/issues/414)) ([77577f9](https://github.com/superlinked/sie/commit/77577f969ed6ed659a1ba0c0db78e1aa73ba11b9))

## [0.8.3](https://github.com/superlinked/sie/compare/v0.8.2...v0.8.3) (2026-09-26)


### Features

* **examples:** add a typed-decisions verification example ([#362](https://github.com/superlinked/sie/issues/362)) ([d4e00b3](https://github.com/superlinked/sie/commit/d4e00b3b33701e150d28fe191df4a50d2bc96416))
* **examples:** add watermark robustness eval (translation vs paraphrase) ([#296](https://github.com/superlinked/sie/issues/296)) ([a7c37ac](https://github.com/superlinked/sie/commit/a7c37ace008d4576a96e2085780441fa48249796))
* **examples:** refresh typed-decisions evidence on a faster server and add GLiNER2.5-Decide ([#376](https://github.com/superlinked/sie/issues/376)) ([8b4dc45](https://github.com/superlinked/sie/commit/8b4dc459dea70ca9bf9ff2320a459663b88ba2a3))
* **server:** add GLiFormer multi-task extraction models ([#358](https://github.com/superlinked/sie/issues/358)) ([28a07f5](https://github.com/superlinked/sie/commit/28a07f500490c8bd2653b68f83baf3718cb70b95))
* **server:** encode GLiClass label groups separately by default ([#364](https://github.com/superlinked/sie/issues/364)) ([71b395f](https://github.com/superlinked/sie/commit/71b395fee4564df7a33fdc47561427c2a5044c4e))
* **server:** GLiClass task prompts, few-shot examples and label groups, plus instruct, Opir and multilingual models ([#355](https://github.com/superlinked/sie/issues/355)) ([bc1d66e](https://github.com/superlinked/sie/commit/bc1d66ef3df2beb93763a0bf874cd41e0b221d89))
* **server:** relations from GLiNER relex models, plus GLiNER bi-encoder v2 and PII models ([#356](https://github.com/superlinked/sie/issues/356)) ([5914e91](https://github.com/superlinked/sie/commit/5914e9111443ba84999d559419a3be6fed23d236))
* **server:** replay GLiClass forwards as CUDA graphs ([#367](https://github.com/superlinked/sie/issues/367)) ([7afc169](https://github.com/superlinked/sie/commit/7afc1691422c386ba276a2277c81675efff34943))
* **server:** serve GLiNER2.5-Decide typed-decision models ([#368](https://github.com/superlinked/sie/issues/368)) ([2bbbc54](https://github.com/superlinked/sie/commit/2bbbc5400cc3926501fa1a706b12bf578e31c373))
* **server:** serve Laya typed-decision models through extract ([#353](https://github.com/superlinked/sie/issues/353)) ([5162aa7](https://github.com/superlinked/sie/commit/5162aa7d006e3c5fb0d8f26f967c049bb63ccd79))


### Bug Fixes

* **examples:** follow the screenshot-mining and multi-vector page selections ([#349](https://github.com/superlinked/sie/issues/349)) ([72c74bb](https://github.com/superlinked/sie/commit/72c74bb2135b9960cbc2bf20c46c361589484d36))
* **examples:** score /structured-output's amended run, and drop the last display claim ([#352](https://github.com/superlinked/sie/issues/352)) ([26c81c2](https://github.com/superlinked/sie/commit/26c81c2483dd59a6d91575fb759423a25d7d81f7))
* **examples:** score the detect and image-classify pages as they now publish ([#350](https://github.com/superlinked/sie/issues/350)) ([e48c1a6](https://github.com/superlinked/sie/commit/e48c1a64b000754d674a9f0d02090f5fece81ff4))
* **examples:** score the redact composition, and stop both examples describing their pages ([#357](https://github.com/superlinked/sie/issues/357)) ([e9815c3](https://github.com/superlinked/sie/commit/e9815c332f967cbc4b1ef2635ed9bd04024023b3))
* **examples:** stop chat and caption-vqa describing what their pages display ([#351](https://github.com/superlinked/sie/issues/351)) ([2e3c45e](https://github.com/superlinked/sie/commit/2e3c45ec8cdb7e6e7ea14ca6edc8e6b876ebd381))
* **examples:** stop guardrails and speech-to-text describing what their pages display ([#354](https://github.com/superlinked/sie/issues/354)) ([79ae97e](https://github.com/superlinked/sie/commit/79ae97ea007ef3bd07c1efdb700edfb5c80ac540))
* **gliformer:** bound span decoding and keep padding out of it ([#375](https://github.com/superlinked/sie/issues/375)) ([0ee26b0](https://github.com/superlinked/sie/commit/0ee26b0337c82c11a2792607e90c4cf702ca3a39))
* **knowledge-graph:** narrow two relation schemas and re-pin the evidence ([#348](https://github.com/superlinked/sie/issues/348)) ([72a9924](https://github.com/superlinked/sie/commit/72a9924fb48894b44711ae9a92c9b919d3039273))
* **mcp:** window GLiNER extract and redact by words so the whole text is read ([#359](https://github.com/superlinked/sie/issues/359)) ([35e711b](https://github.com/superlinked/sie/commit/35e711bf6bde4ff0694b56e58d87b698b93d15ff))
* **server:** bound subword length of long words in GLiNER adapters ([#380](https://github.com/superlinked/sie/issues/380)) ([894a017](https://github.com/superlinked/sie/commit/894a0175749e4da71c6239dc4ea1c6bbaf8ebfae))
* **server:** limit the label prompt of GLiNER-family extract requests ([#381](https://github.com/superlinked/sie/issues/381)) ([5aa0287](https://github.com/superlinked/sie/commit/5aa0287c66e4916f0919660eef6348d0bfbc98b6))
* **server:** reject oversized item text at encode, score, and extract ingress ([#366](https://github.com/superlinked/sie/issues/366)) ([7bd6192](https://github.com/superlinked/sie/commit/7bd61929a0438be8bd785ef161885f54f7169a75))
* **server:** split GLiNER2 documents in linear time ([#371](https://github.com/superlinked/sie/issues/371)) ([359c4f0](https://github.com/superlinked/sie/commit/359c4f08a9005a7e24dd9b43ee32db7d0c43665c))
* **sparse:** score the three cards the page shows and the run behind them ([#346](https://github.com/superlinked/sie/issues/346)) ([c93f18a](https://github.com/superlinked/sie/commit/c93f18a089a4f5cac8b0f1ae80d0c559ac3b7622))


### Performance Improvements

* **gliformer:** measure each task prompt once and skip the per-request eval() ([#365](https://github.com/superlinked/sie/issues/365)) ([d41ba7f](https://github.com/superlinked/sie/commit/d41ba7fb828cedb6a08f4c4028c6ce621385168f))
* **models:** load three GLiClass models with bucketed CUDA graphs ([#372](https://github.com/superlinked/sie/issues/372)) ([a3a6429](https://github.com/superlinked/sie/commit/a3a642981dddd3d6e6c1e2a57ca625e58a62538f))

## [0.8.2](https://github.com/superlinked/sie/compare/v0.8.1...v0.8.2) (2026-09-23)


### Bug Fixes

* **release:** rehearse all artifacts before publication ([#342](https://github.com/superlinked/sie/issues/342)) ([cf2b732](https://github.com/superlinked/sie/commit/cf2b732028703eb6f20cf7db144664f2216eb7d4))

## [0.8.1](https://github.com/superlinked/sie/compare/v0.8.0...v0.8.1) (2026-09-23)


### Features

* **examples:** rebuild the chat example around the recorded multi-turn run ([#338](https://github.com/superlinked/sie/issues/338)) ([25c857e](https://github.com/superlinked/sie/commit/25c857e0ea1a639884ff1f9abbf50d20113327f3))


### Bug Fixes

* **release:** repair audio and CUDA 13 build checks ([#340](https://github.com/superlinked/sie/issues/340)) ([605b3fe](https://github.com/superlinked/sie/commit/605b3fea9e6e8630cf431dae0943fce529540c44))

## [0.8.0](https://github.com/superlinked/sie/compare/v0.7.3...v0.8.0) (2026-09-23)


### ⚠ BREAKING CHANGES

* **server:** `extra_launch_args` may not carry `--nccl-port`, `--host` or `--port`, in any unambiguous abbreviation or `--flag=value` spelling. A profile carrying one fails to load, and the config service refuses the write that would create it, so profiles written straight through the config API need the same edit as the ones shipped in a chart. Replace `--nccl-port` with the `adapter_options.loadtime.nccl_port` option, which applies above `tensor_parallel_size: 1` and is reserved before the flag is passed. Remove `--host` and `--port`: the server passes both for the HTTP listener it talks to.
* **server:** a load-time option that no adapter constructor accepts is refused when the model loads instead of being ignored. `extra_launch_args` may not carry placement flags (including unambiguous abbreviations) and `extra_env` may not set `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`. The SGLang embedding adapter no longer accepts `pooling_method`. SGLang launch arguments spell the width as `--tensor-parallel-size` for every profile.

### Features

* carry inline video through the queued chat completions path ([#329](https://github.com/superlinked/sie/issues/329)) ([d0633d1](https://github.com/superlinked/sie/commit/d0633d141aa0ce088bed3f447d228c21658e94f5))
* **ci:** add CI and release automation ([4e110b9](https://github.com/superlinked/sie/commit/4e110b9ca86aaf10476ebda3cb789fc9209994b4))
* **config:** add GLM-5.3-Flash across eight accelerators ([#324](https://github.com/superlinked/sie/issues/324)) ([a913d0c](https://github.com/superlinked/sie/commit/a913d0cfd4d5110f685d277d9941c5d081a9ee43))
* **examples:** add detect, image-classify and speech-to-text evaluations ([#313](https://github.com/superlinked/sie/issues/313)) ([8b4f3d4](https://github.com/superlinked/sie/commit/8b4f3d460dec5ceabe1a09872f82996ae8b743fe))
* **examples:** add five recorded task evaluations, with evidence on HuggingFace ([#310](https://github.com/superlinked/sie/issues/310)) ([7d6e11d](https://github.com/superlinked/sie/commit/7d6e11d88452cb9cc72c378914e9625edfdc6032))
* **examples:** add image-search and visual-document-search evaluations ([#314](https://github.com/superlinked/sie/issues/314)) ([c303dfc](https://github.com/superlinked/sie/commit/c303dfc7f7a0c0000bc6338ca20fcf40e6ee2678))
* **examples:** add ocr-two-stage, a recorded two-stage OCR evaluation ([#303](https://github.com/superlinked/sie/issues/303)) ([4202f7d](https://github.com/superlinked/sie/commit/4202f7d96ab84261d8fb88c1a32d0179ea132e34))
* **examples:** add three recorded task evaluations, with evidence on HuggingFace ([#311](https://github.com/superlinked/sie/issues/311)) ([8be1e04](https://github.com/superlinked/sie/commit/8be1e04a78bf2c347d10076b97b1a840b7d23d02))
* **examples:** measure whether a second call earns its place on doc field extraction ([#336](https://github.com/superlinked/sie/issues/336)) ([f4521a9](https://github.com/superlinked/sie/commit/f4521a9077dcd334c138e8372b9088469d39f82b))
* **examples:** re-derive the yes-or-no figure for /structured-output ([#335](https://github.com/superlinked/sie/issues/335)) ([8333afa](https://github.com/superlinked/sie/commit/8333afa28f5bf6bc151b0cf5bbadab06fc1f9713))
* **examples:** score four guardrail models on the same twelve inputs ([#319](https://github.com/superlinked/sie/issues/319)) ([6794e34](https://github.com/superlinked/sie/commit/6794e348ea50d995ad8da7a611b58ec70da92e4e))
* **examples:** score grounded answers in chat, move the incident run to its own example ([#317](https://github.com/superlinked/sie/issues/317)) ([5cc5580](https://github.com/superlinked/sie/commit/5cc5580f110092eeffd67ce5b6bfe8db12311c60))
* **helm:** add a tested high-availability values composition ([#274](https://github.com/superlinked/sie/issues/274)) ([0560f01](https://github.com/superlinked/sie/commit/0560f017155fa4097ec9da0bd456100e4f33aca5))
* **helm:** make the worker /dev/shm size configurable per pool ([#302](https://github.com/superlinked/sie/issues/302)) ([e203682](https://github.com/superlinked/sie/commit/e2036826329065ee35cd84fccba696656a379cee))
* **models:** add google/translategemma-4b-it ([40ae372](https://github.com/superlinked/sie/commit/40ae37238b6a09b0abfeeaa6fbf645d292edcced))
* **models:** add google/translategemma-4b-it ([979961b](https://github.com/superlinked/sie/commit/979961b840604ef04ccc202bbd081e3534fb4552))
* **models:** add Qwen3-VL-8B-Instruct with text, image, and video input ([#323](https://github.com/superlinked/sie/issues/323)) ([92bd4bb](https://github.com/superlinked/sie/commit/92bd4bba8c93a026bd243780daf40e74e273eb13))
* **server:** accept inline video in local chat completions ([#321](https://github.com/superlinked/sie/issues/321)) ([0fbe99b](https://github.com/superlinked/sie/commit/0fbe99b446fe393e79088f9b3c927a40e52cf8b8))
* **server:** move the CUDA 13 SGLang bundle to 0.5.20 for glm5_next ([#320](https://github.com/superlinked/sie/issues/320)) ([ac2358c](https://github.com/superlinked/sie/commit/ac2358c7ed99e7f21943e089da90e3c35fbe7c1f))
* **server:** parse and force GLM tool calls on the queued route ([#328](https://github.com/superlinked/sie/issues/328)) ([84b1a7f](https://github.com/superlinked/sie/commit/84b1a7f8c6eb932af02516deae55d3b87aea63b4))
* **server:** serve one model across several GPUs with tensor parallelism ([#282](https://github.com/superlinked/sie/issues/282)) ([a03f5db](https://github.com/superlinked/sie/commit/a03f5dbf878db47b6a8418c6c4b9f530b486ff88))


### Bug Fixes

* **api:** constrain native stream execution evidence pairs ([7cfa50e](https://github.com/superlinked/sie/commit/7cfa50e73068354808f5b6430c248c494ec2216e))
* **api:** restrict stream evidence to successful terminal chunks ([f256d4e](https://github.com/superlinked/sie/commit/f256d4e496f066f5cb510e18e3f9ad61aa337387))
* bound diagnostic decoding and preserve grammar refusal metadata ([b70cca0](https://github.com/superlinked/sie/commit/b70cca055565590f88b07c7a65914bb468006bb4))
* **ci:** serialize mise bootstrap to protect Node GPG state ([538daff](https://github.com/superlinked/sie/commit/538daff41ca20ee27a69f26bda73dd190bcff35a))
* **ci:** serialize mise bootstrap to protect Node GPG state ([996b07f](https://github.com/superlinked/sie/commit/996b07feedc2a55cebd6962895e5d7a0d7afc0b8))
* **ci:** serialize mise bootstrap to protect Node GPG state ([#287](https://github.com/superlinked/sie/issues/287)) ([538daff](https://github.com/superlinked/sie/commit/538daff41ca20ee27a69f26bda73dd190bcff35a))
* **config:** add Qwen3.8 grammar fallback ([#258](https://github.com/superlinked/sie/issues/258)) ([1c7bbe8](https://github.com/superlinked/sie/commit/1c7bbe806c1f1fba9929f96e4b4a96b8c462d2fb))
* **config:** keep GLM-5.3-Flash reasoning private on every route ([#326](https://github.com/superlinked/sie/issues/326)) ([1ffb19c](https://github.com/superlinked/sie/commit/1ffb19c4a8b1b42c30dd344a6c85abe036186597))
* document observed images in server generation usage ([81aecec](https://github.com/superlinked/sie/commit/81aececaca31a1518102f209eeaefa878b81c9c2))
* **examples:** record Granite Guardian through chat completions on guardrails ([#316](https://github.com/superlinked/sie/issues/316)) ([86f4e1e](https://github.com/superlinked/sie/commit/86f4e1ed56b317614e040fd88548341a852a28c9))
* **gateway:** keep the served surface when an authoritative export shrinks it ([#270](https://github.com/superlinked/sie/issues/270)) ([c65aee5](https://github.com/superlinked/sie/commit/c65aee57224d93c036490f601092bf2c8e165ee9))
* **gateway:** pass the invalid_guard_verdict worker code through ([#297](https://github.com/superlinked/sie/issues/297)) ([7a8b09b](https://github.com/superlinked/sie/commit/7a8b09b6db1c206e21bb2b85b7af415e5f644802))
* **gateway:** refuse requests when the auth configuration is an error ([#269](https://github.com/superlinked/sie/issues/269)) ([8c84419](https://github.com/superlinked/sie/commit/8c84419ac4c4882b081aeda3413cd66b86dab191))
* **generate:** preserve image usage and complete execution evidence ([d266205](https://github.com/superlinked/sie/commit/d2662052bd53a017b300a64a246f4989f4f8fe30))
* **generate:** preserve image usage and complete execution evidence ([c9e9b7e](https://github.com/superlinked/sie/commit/c9e9b7e117ab8de4128a6ab10e7ce2be20734352))
* **generate:** preserve image usage and complete execution evidence ([#286](https://github.com/superlinked/sie/issues/286)) ([d266205](https://github.com/superlinked/sie/commit/d2662052bd53a017b300a64a246f4989f4f8fe30))
* **generation:** require explicit streamed candidate indexes ([c0aca44](https://github.com/superlinked/sie/commit/c0aca4438f1fe1359a8a0ef704ef592e49dd193f))
* **helm:** make KEDA hook Job resources configurable ([#268](https://github.com/superlinked/sie/issues/268)) ([5e726f6](https://github.com/superlinked/sie/commit/5e726f64be7150f47fb08397d4e444ed0450030c))
* identify unsupported Outlines JSON Schema type values ([729cadc](https://github.com/superlinked/sie/commit/729cadcfb5bd7f75c7af28899efe93ca319d794c))
* identify unsupported Outlines JSON Schema type values ([0c0408b](https://github.com/superlinked/sie/commit/0c0408b1de443f7309c71660bdd3cccd29ca37d0))
* identify unsupported Outlines JSON Schema type values ([#289](https://github.com/superlinked/sie/issues/289)) ([729cadc](https://github.com/superlinked/sie/commit/729cadcfb5bd7f75c7af28899efe93ca319d794c))
* isolate grammar followers and type malformed backend errors ([4c5e05f](https://github.com/superlinked/sie/commit/4c5e05fe1ce5cd4fafe99f4e79df6c83b6b7a0b8))
* **mcp:** parse the Host header before trusting it for the OAuth origin ([27ae3a1](https://github.com/superlinked/sie/commit/27ae3a18033a09a1c9c3f18de6bcef1d51f37db4))
* **mcp:** parse the Host header before trusting it for the OAuth origin ([604449a](https://github.com/superlinked/sie/commit/604449a4a435c0bc4fe2bb2957a1758f7d1e27f8))
* **mcp:** stop deriving the OAuth origin from X-Forwarded headers ([#292](https://github.com/superlinked/sie/issues/292)) ([f5c4451](https://github.com/superlinked/sie/commit/f5c4451f1cfc9a2d98dffc5cb94b08ad2d38efa0))
* **mcp:** validate bracketed IPv6 before advertising origins ([a66f6a0](https://github.com/superlinked/sie/commit/a66f6a096153e7dd8c41197e74bc8d9238c1823c))
* **mcp:** validate Host before parsing OAuth request origins ([d9507f5](https://github.com/superlinked/sie/commit/d9507f5a896ccdc2d0c8ffaa89e7b39d5c95b523))
* **models:** bound translategemma prompts to the documented 2K input context ([ac810ad](https://github.com/superlinked/sie/commit/ac810ad01fb2e9744b47a29c7537d28f4e4e520a))
* **models:** pin MADLAD to greedy sampling by default ([b0f0eeb](https://github.com/superlinked/sie/commit/b0f0eebf4370d6f151eba98cc1704750617996a5))
* **models:** pin MADLAD to greedy sampling by default ([a968874](https://github.com/superlinked/sie/commit/a968874ce724c4b9dc5c8a61313188655705f4e9))
* **models:** pin the triton attention backend for translategemma ([2dfe7b2](https://github.com/superlinked/sie/commit/2dfe7b25778f67ac37083a2e1244f627fce3e6c4))
* omit logprobs for rewritten guard verdicts ([ba8c3b1](https://github.com/superlinked/sie/commit/ba8c3b11e98711b974bef5f07d8ba15a6e5bcbbd))
* preserve generation progress and reject invalid guard verdicts ([424f7ae](https://github.com/superlinked/sie/commit/424f7ae15dc1fe4e7e66a171160322f38264dedd))
* preserve generation progress and reject invalid guard verdicts ([398c673](https://github.com/superlinked/sie/commit/398c673885bd94e0c5f047240ae3289a04f72754))
* preserve generation progress and reject invalid guard verdicts ([#285](https://github.com/superlinked/sie/issues/285)) ([424f7ae](https://github.com/superlinked/sie/commit/424f7ae15dc1fe4e7e66a171160322f38264dedd))
* preserve grammar-safe generation defaults ([#261](https://github.com/superlinked/sie/issues/261)) ([3b16ffb](https://github.com/superlinked/sie/commit/3b16ffbca4ee5fa816f9636b9b998a3e740830ff))
* preserve TensorRT-LLM completion text and stop alignment ([#267](https://github.com/superlinked/sie/issues/267)) ([d345bc0](https://github.com/superlinked/sie/commit/d345bc0a0663e587687ec535c75d3aa7004f844b))
* **release:** format generated SDK package metadata ([#339](https://github.com/superlinked/sie/issues/339)) ([36bd49e](https://github.com/superlinked/sie/commit/36bd49e15f6817bbb26d91f988fcba8cab3a49c4))
* **sdk:** declare terminal streaming execution evidence ([0261183](https://github.com/superlinked/sie/commit/026118304fdd167a224678ac93bf0e7f70a124e7))
* **sdk:** declare terminal streaming execution evidence ([#283](https://github.com/superlinked/sie/issues/283)) ([0261183](https://github.com/superlinked/sie/commit/026118304fdd167a224678ac93bf0e7f70a124e7))
* **sdk:** document terminal streaming execution evidence ([f3a05ba](https://github.com/superlinked/sie/commit/f3a05ba287f4d5a96afe4d5f72be3abceacdd352))
* **server:** bound native encode, score and extract request bodies ([#271](https://github.com/superlinked/sie/issues/271)) ([8479f1c](https://github.com/superlinked/sie/commit/8479f1c8beff090da711456dcddbe03abb899965))
* **server:** evict the least recently used group when two blocks cost the same ([#294](https://github.com/superlinked/sie/issues/294)) ([120059f](https://github.com/superlinked/sie/commit/120059fd632d119c6d8cb91bcf96068ef452515e))
* **server:** fetch model weights outside the registry load lock ([#272](https://github.com/superlinked/sie/issues/272)) ([394df63](https://github.com/superlinked/sie/commit/394df634824eb7cde4fafa38eee70cc46258eed7))
* **server:** force complete GLM argument pairs and reject oversized GLM calls ([#330](https://github.com/superlinked/sie/issues/330)) ([079647d](https://github.com/superlinked/sie/commit/079647d52261063aa7fa9066b1393a14d0b2976c))
* **server:** keep inline media payloads out of SGLang child logs ([#325](https://github.com/superlinked/sie/issues/325)) ([d8573f2](https://github.com/superlinked/sie/commit/d8573f24fc357b3e57df94c06ac7a12f2c6784b0))
* **server:** map GroundingDINO detections back onto the caller's labels ([#277](https://github.com/superlinked/sie/issues/277)) ([958414c](https://github.com/superlinked/sie/commit/958414c5b376bb370da608b6bbb957b20556457e))
* **server:** narrow validated terminal result type ([56efe5f](https://github.com/superlinked/sie/commit/56efe5fbe2abf18f30f3d19d9feb14cbe04b6ee4))
* **server:** pin cuda-tile for TensorRT-LLM ([#254](https://github.com/superlinked/sie/issues/254)) ([6484fab](https://github.com/superlinked/sie/commit/6484fabdcf5365ff9e4d0381e95a301a524e7ab4))
* **server:** read Qwen2.5-style tool calls as Hermes JSON on the queued route ([#332](https://github.com/superlinked/sie/issues/332)) ([d8494f3](https://github.com/superlinked/sie/commit/d8494f3ff9642ebdd0ccf06c1d8c03fc23badb97))
* **server:** refuse listener flags in extra_launch_args ([#304](https://github.com/superlinked/sie/issues/304)) ([7a68262](https://github.com/superlinked/sie/commit/7a68262a0f05e6cc42790b77fc779e58ec2696e0))
* **server:** reject failed SGLang generation terminals ([829f80c](https://github.com/superlinked/sie/commit/829f80ca4a5dceea1defc9c9891b6e1111bdf9e7))
* **server:** reject failed SGLang generation terminals ([3bc140d](https://github.com/superlinked/sie/commit/3bc140d29214c8410267771f24b988da59864ebf))
* **server:** reject failed SGLang generation terminals ([#284](https://github.com/superlinked/sie/issues/284)) ([829f80c](https://github.com/superlinked/sie/commit/829f80ca4a5dceea1defc9c9891b6e1111bdf9e7))
* **server:** reject malformed backend finish metadata ([2be0155](https://github.com/superlinked/sie/commit/2be0155f8ef1ff0eda201739e87fca1a0ed5d6e4))
* **server:** report a valueless --mm-process-config instead of raising ([#333](https://github.com/superlinked/sie/issues/333)) ([2f7ad9d](https://github.com/superlinked/sie/commit/2f7ad9db0dff6781210bb28bf3567eff2436a9f1))
* **server:** require a usable startup budget for SGLang profiles ([#301](https://github.com/superlinked/sie/issues/301)) ([038a8d9](https://github.com/superlinked/sie/commit/038a8d9116a0bf6f776809c9d8355b3741f5d4dc))
* **server:** require complete generation candidates ([afaab57](https://github.com/superlinked/sie/commit/afaab574e6d035f399fce98029281e9c2f2ef507))
* **server:** ship FFmpeg shared libraries in the SGLang runtime image ([#322](https://github.com/superlinked/sie/issues/322)) ([9d98037](https://github.com/superlinked/sie/commit/9d9803790a7c582da0d7232be326177a78508d92))
* **server:** tell SGLang when a native generate request starts inside reasoning ([#327](https://github.com/superlinked/sie/issues/327)) ([26702c7](https://github.com/superlinked/sie/commit/26702c7a9e5b78326692b2c811c36f91ad8c9db1))
* **server:** validate video pixel and frame counts before the budget arithmetic ([#337](https://github.com/superlinked/sie/issues/337)) ([703841a](https://github.com/superlinked/sie/commit/703841a3871cbd0838b6c3be93886e8cc603241a))
* **tasks:** stop expanding possibly-empty arrays bare under set -u ([#278](https://github.com/superlinked/sie/issues/278)) ([e0084c7](https://github.com/superlinked/sie/commit/e0084c78c3cd67b044c4968fc2d2212967a74bb3))
* **toolchain:** upgrade Rust to 1.98.1 and patch rustls ([#276](https://github.com/superlinked/sie/issues/276)) ([a1f6fab](https://github.com/superlinked/sie/commit/a1f6fab356cbff88609a7d999c8e3b3fd02e2365))
* **tooling:** use canonical Rust LLVM component ([#256](https://github.com/superlinked/sie/issues/256)) ([2183bc1](https://github.com/superlinked/sie/commit/2183bc1c3e7b034a8219e8446f99954f601eb87e))
* **ts-sdk:** decode base64 data URLs with media-type parameters ([#247](https://github.com/superlinked/sie/issues/247)) ([21289a1](https://github.com/superlinked/sie/commit/21289a1798a54fcce1b556bcd01ec0b07ff025c2))
* validate complete first guard verdict evidence ([514b07f](https://github.com/superlinked/sie/commit/514b07fffc4b5f84985d5861cb12fc1de0564fd5))
* validate unsupported template placeholders ([#249](https://github.com/superlinked/sie/issues/249)) ([0508e17](https://github.com/superlinked/sie/commit/0508e17aa323c7773be0d9d58c85038d7d9b043e))

## v0.7.3 (2026-09-03)

### Highlights

This release adds MADLAD translation and improves how generation requests finish, fail, and cancel.

### Features

- Translate text with `google/madlad400-3b-mt`, served through CTranslate2 with native request batching. The initial profile uses FP32 and supports up to 512 input and 512 output tokens.
- An opt-in TensorRT-LLM bundle provides an encoder-decoder adapter on CUDA 13. It is not the default backend for the model catalog.
- The Rust/Candle worker implementation is now included, covering native embeddings and ColBERT scoring.
- Converted serving artifacts can be pinned and verified before loading, then reused from the local cache for offline serving.

### Bug fixes

- Cancelled generation streams now close their upstream requests, and model unloading drains active generation before releasing the runtime.
- Model-load failures and generation errors remain errors through streaming and buffered responses. Python and TypeScript clients retain useful error codes, invalid-parameter details, and validated retry hints without exposing raw backend diagnostics.
- Streaming support is reported in model capabilities. Unsupported streaming requests are rejected before execution.
- Encoder-decoder models enforce separate input and output limits instead of incorrectly treating them as one shared context window.

## v0.7.2 (2026-08-27)

### Highlights

Qwen3.8 joins the model catalog, Alibaba Cloud deployments gain native object-storage support, and a broad set of fixes improves SDK errors, batching, and self-hosted reliability.

### Features

- Added `Qwen/Qwen3.8-27B-FP8` for text and image generation, with tool calling and structured output. Alongside the conservative default profile, explicit H100, H200, and RTX PRO 6000 profiles support a 256K context window. These profiles return answers without a separate thinking mode.
- Added native Alibaba Object Storage Service support for queued payloads and SDK storage access, plus ACK Helm settings and RRSA workload identity.
- Self-hosted clusters can configure file-backed and replicated NATS work queues instead of relying only on the default in-memory, single-replica queue.

### Bug fixes

- Python and TypeScript SDKs detect incomplete batch responses instead of silently pairing results with the wrong inputs. Mixed text-and-image batches retain their input ordering, and multimodal embedding models batch text-only inputs correctly.
- Generation failures, including empty output and model-loading errors, are surfaced consistently. Retry handling better distinguishes a model still loading from a permanent failure, and stream errors retain their request identifiers.
- The OpenAI-compatible embeddings endpoint rejects unsupported `dimensions` values instead of silently returning a different vector width. Cold loads return a retryable response rather than holding the request open throughout model loading.
- Invalid image data receives a useful input error, unknown model identifiers include nearby matches, and non-finite reranker scores are rejected.
- Model eviction no longer leaves queued requests waiting indefinitely or blocks unrelated requests while a worker shuts down. Failed engine starts release their ports and report the underlying crash instead of a misleading timeout.
- Helm deployments gain gateway disruption protection and shutdown budgets, ingress timeouts aligned with model loading, and fixes for KEDA scale-to-zero checks and ACK storage permissions.
- ColPali and ColQwen checkpoint revisions are pinned correctly for repeatable loading.

### Performance improvements

- SGLang compiler caches can persist across worker restarts, with separate cache entries for incompatible GPU and runtime combinations.
- Qwen3.8 hardware profiles tune speculative decoding and scheduling.

### Upgrade notes

- The CUDA 13 `gemma` bundle is renamed to `sglang-cu130`. Update explicit bundle selections and image references from `cuda13-gemma` to `cuda13-sglang-cu130`.
- The TypeScript SDK adds the explicit `timeoutMs` option. The older `timeout` option remains a millisecond-based alias.
- File-backed queues are opt-in. Changing the setting does not convert existing NATS streams; existing streams need a planned drain and recreation. Replication also requires a NATS cluster.

## v0.7.1 (2026-08-09)

Docling OCR now explicitly uses the English recognizer, fixing English words being joined together. GLiNER rejects blank documents and label prompts that leave no room for document text before running extraction.

## v0.7.0 (2026-08-08)

### Bug fixes

- Python and TypeScript clients handle malformed generation responses and unexpected redirects as clear errors, without copying response bodies into diagnostics.
- Queued extraction results retain the input item identifier, so callers can associate results with their documents.
- Grounding DINO normalizes free-form detection prompts to the format expected by the model.
- Models selected through `SIE_PINNED_MODELS` remain resident when starting the server. Inconsistent pinned-model and model-filter settings are rejected at startup.

## v0.6.30 (2026-08-07)

Qwen3.6 thinking profiles enable CUDA graphs and overlapping scheduling while retaining non-speculative decoding for reasoning and structured-output compatibility.

## v0.6.29 (2026-08-07)

Gemma 4 thinking profiles gain speculative decoding with the matching assistant model. Separate non-speculative profiles remain available for structured output, preserving the selected context window and thinking mode.

## v0.6.28 (2026-08-07)

### Features

- Qwen3.6 and Gemma 4 non-thinking profiles gain tuned speculative-decoding configurations for long-context generation.
- Structured-output routing can select a profile-specific, non-speculative counterpart that preserves the requested context window and thinking mode.

### Bug fixes

- Speculative draft models use pinned revisions and are prepared alongside locally cached main models. An unrelated cached revision no longer satisfies an explicitly requested model revision.

## v0.6.27 (2026-08-06)

### Highlights

Generation gained a direct-server Responses endpoint and more reliable handling of model-specific reasoning, while the retrieval catalog expanded with multilingual dense and late-interaction models.

### Features

- Added `lightonai/mLateOn` for multivector embeddings and scoring, and `ibm-granite/granite-embedding-97m-multilingual-r2` for dense embeddings.
- Added stateless, non-streaming text requests at the direct server's `/v1/responses` endpoint, with explicit errors for unsupported options.
- Added hardware-specific long-context and thinking profiles for selected Qwen and Gemma models. Context and output limits remained profile-specific; the default model settings were not expanded globally.
- Enabled generation streams over the local worker-ingest connection, including request cancellation.

### Bug fixes

- Prevented Qwen and Gemma reasoning blocks from appearing in visible answers when thinking is disabled, including delimiters split across streamed chunks.
- Enabled Python clients to retry capacity failures received before generation starts, including failures delivered inside an SSE stream.
- Kept Docling's normal document parsing available when optional OCR assets fail to initialize.
- Corrected native extraction image preprocessing and preserved Qwen3-VL reranker batching with newer Transformers versions.
- Redirected the server's outdated root playground to its interactive API documentation.

## v0.6.26 (2026-08-02)

Added H100 FP8 generation profiles for `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.6-35B-A3B`, and `google/gemma-4-31B-it`. The newly added 35B Qwen and 31B Gemma configurations initially exposed an 8K context window, rather than their checkpoints' full native context.

## v0.6.25 (2026-07-30)

### Features

- Added `Qwen/Qwen3-Embedding-8B` for text embeddings.

### Bug fixes

- Added early validation of OpenAI-compatible embedding requests containing more than 256 inputs to prevent oversized result payloads.
- Applied supported sequence-length limits to GLiNER and NuNER model configurations.
- Bounded recovery work when an invalid input affects a shared encoding batch, preventing repeated decoding failures from triggering unbounded retries of smaller batches.

## v0.6.24 (2026-07-26)

### Features

- Added exact adapter-revision pinning to LoRA entries in model configuration for reproducible loading.

### Bug fixes

- Included missing tokenizer dependencies in the affected model configurations.

### Performance improvements

- Cached MUVERA projection state across requests, avoiding reconstruction of the same random projection structures for every encoding operation.

## v0.6.23 (2026-07-24)

### Highlights

The direct server's `/v1/generate` endpoint gained image-input and structured-output support. Python and TypeScript SDKs also gained helpers for image inputs, grammars, and Responses; the Responses helpers covered stateless, non-streaming text requests.

### Features

- Added `naver/v-splade-quality` for sparse text and image embeddings.

### Bug fixes

- Corrected context-sensitive structured-output schema validation and made malformed grammar errors consistent.
- Restored trained ColBERT projections and query-expansion behavior, including the ColBERTv2 and Jina ColBERT retrieval recipes.
- Serialized concurrent tokenizer and hidden-state operations that could otherwise interfere with one another.
- Preserved pinned revisions when loading trusted model code, including fallback paths.
- Removed unsupported visual MUVERA profiles from the advertised catalog.

## v0.6.22 (2026-07-22)

Docling gained support for verified, immutable model artifacts. Staged file-inventory and hash checks made missing or mismatched assets explicit instead of silently using a different artifact set.

## v0.6.21 (2026-07-21)

### Highlights

This release added a text-reranking compatibility API and expanded the embedding and transcription catalog, alongside fixes to retrieval and vision-model execution.

### Features

- Added Cohere-compatible text-only reranking at `/v1/rerank` and `/v2/rerank`, with strict validation of supported request fields and complete-result handling.
- Added `Snowflake/snowflake-arctic-embed-s` for text embeddings and `openai/whisper-large-v3-turbo` for audio transcription.

### Bug fixes

- Corrected `Alibaba-NLP/gte-Qwen2-7B-instruct` serving to use its checkpoint's bidirectional embedding implementation rather than a causal generation implementation.
- Restored the 512-token capacity of `prithivida/Splade_PP_en_v2` while keeping its retrieval-specific query and document limits separate.
- Prevented concurrent ColPali forwards from interfering with Transformers' output recording and stopped temporary tensors from accumulating between requests.
- Corrected model discovery for an explicitly empty selection, which previously advertised every model in the bundle.
- Added validation for blank reranking inputs and filtered relation results whose endpoints were not selected by the extraction request.

## v0.6.20 (2026-07-18)

### Highlights

The model catalog expanded with compact multilingual retrieval and text-classification options. Generative OCR models gained a shared SGLang serving path with continuous batching.

### Features

- Added `intfloat/multilingual-e5-small`, `tencent/R3-embedding-0.6b`, and `tencent/R3-rerank-0.6b`.
- Added `fastino/gliguard-LLMGuardrails-300M` for text classification.
- Enabled LightOnOCR, PaddleOCR-VL, and GLM-OCR serving through the generative OCR adapter.

### Bug fixes

- Corrected classification-threshold and multi-label handling in GLiNER2-based classification.
- Corrected GLiREL entity offsets and relation text when mapping tokenized inputs back to the original text.

## v0.6.19 (2026-07-14)

### Bug fixes

- Corrected unknown-model responses to return `404` instead of `500`.
- Marked permanently failed model loads as terminal failures, preventing queued requests from waiting for a model that cannot become ready.
- Preserved one multivector result per input, in input order, when encoding with the ColBERT adapter.
- Restored Florence-2 processor compatibility and pinned offline chat-template rendering to the configured tokenizer revision.
- Protected cross-encoder tokenization from concurrent access during inference and token counting.

## v0.6.18 (2026-07-12)

Gateway configuration diagnostics were updated to redact API bearer tokens, administrator tokens, and configuration-service credentials instead of including their values in debug output.

## v0.6.17 (2026-07-09)

### Features

- Added support for multiple GPU worker children behind one sidecar, distributing work according to each child's readiness and queue pressure.
- Added `vidore/colSmol-256M` for text and image multivector embeddings, with an optional MUVERA representation.

### Bug fixes

- Kept worker IPC health checks responsive when GPU health inspection fails.
- Released cancelled scheduler reservations and bounded queue admission through completion, preventing cancelled work from leaving a worker appearing permanently busy.

## v0.6.16 (2026-07-07)

### Bug fixes

- Restored NV-Embed-v2's native encoding recipe, including its instruction-aware latent-attention pooling, instead of generic embedding pooling.
- Applied trained PyLate Dense projection chains in ColBERT adapters and aligned the ModernBERT implementation with the checkpoint's forward pass.
- Restored query and document prefixes on the SentenceTransformer profile for `intfloat/multilingual-e5-large`.
- Fixed scale-from-zero handling for GPU-agnostic requests in multi-profile pools and normalized explicit GPU demand labels consistently.

## v0.6.15 (2026-07-03)

### Highlights

Apple Silicon gained an MLX generation backend for configured models, including Qwen3.5-4B. Self-hosted Helm deployments gained opt-in distributed tracing with a bundled OpenTelemetry collector and optional Tempo backend.

### Bug fixes

- Restored the checkpoint-specific embedding recipes for EmbeddingGemma, GTE-Qwen2, and Stella models, including their tokenizer and query-instruction handling.
- Applied profile runtime options consistently on queued encoding requests and preserved the distinction between unsigned-byte and binary embeddings.
- Corrected out-of-memory errors on the OpenAI-compatible embeddings endpoint to return `503 RESOURCE_EXHAUSTED`.
- Bounded continuous-batch draining so a busy LoRA adapter cannot indefinitely delay other adapters.
- Improved cleanup during model unload and serialized hot-reload changes to the model registry.
- Preserved trace context through embedding rewrites and queue dispatch.
- Prevented late replies from abandoned generation attempts from replacing the active result.

## v0.6.14 (2026-06-26)

Fixed ColBERT query–document pair scoring, including the ModernBERT and rotary variants, so retrieval results can be reranked without server errors. MUVERA encoding now returns the requested dense vectors instead of dropping them from the response.

## v0.6.13 (2026-06-25)

Live model-configuration updates now preserve profile-qualified variants, validate changes before applying them, and unload removed variants safely. Cleanup of large request payloads now tracks the exact stored objects and retries failed deletions.

MCP tools now support document summarization, entity extraction, and masking detected PII. Large-text extraction uses bounded overlapping chunks, and operators can choose models and GPU routing separately for different tools.

## v0.6.12 (2026-06-24)

GLiClass now returns an actionable input-too-long error when the combined label and text input exceeds its context window. The gateway also avoids unnecessary storage deletions for requests that were never offloaded to object storage.

## v0.6.11 (2026-06-23)

### Highlights

This release expands text generation with Gemma 4 and makes self-hosted capacity easier to keep ready for requests.

### Features

- Added Gemma 4 E2B, E4B, and 26B-A4B model configurations in a dedicated `gemma` bundle using CUDA 13.
- Pinned models are now loaded on assigned workers and protected from idle and memory-pressure eviction.
- Logical resource pools can use existing worker capacity through a configurable backing queue pool, with Python and TypeScript SDK support.

### Bug fixes

- Generation requests made while a model is loading receive a retryable response. Queue retries preserve their delivery limits, and worker fallback routing respects the requested pool.
- Helm reports incompatible bundle/platform selections before deploying workers with an unavailable image.

## v0.6.10 (2026-06-22)

### Highlights

This release corrects embedding and object-detection outputs and makes pending generation work visible in the model and cluster-status APIs.

### Features

- Added a self-hostable MCP server for document conversion, image descriptions, document question answering, and structured output. It uses SIE's public inference APIs and requires a configured SIE endpoint, the appropriate models, and authentication settings. Question answering works on the documents supplied to each call, without a persistent index.

### Bug fixes

- Qwen3-VL embeddings now use the model's final normalized hidden state and consistent instruction formatting, including a default for blank instructions.
- Florence-2 detection results now return pixel-space `[x, y, width, height]` bounding boxes.
- Python installations can resolve the `transformers5` bundle without conflicting with the server's dependency constraints.

### Breaking changes

- The bundled Florence-2 base-ft and large configurations now default to object detection instead of OCR. Set the extraction task explicitly if you need OCR.
- Removed the bundled `naver-clova-ix/donut-base-finetuned-rvlcdip` model configuration.
- GLiNER v2.5 default entity thresholds changed to `0.60` for small, `0.55` for medium, and `0.75` for large. Set an explicit threshold to preserve previous extraction behavior.

## v0.6.9 (2026-06-19)

Added per-pool pinned-model settings to the pool API and Python SDK, including profile-qualified model IDs. Helm model preloading now respects each worker's pool, hardware profile, and bundle. LoRA adapters also receive compatible adapter names when their model IDs contain characters that PEFT cannot use directly.

## v0.6.8 (2026-06-16)

Self-hosted pools can now enforce a minimum number of warm workers through KEDA. Active rerankers are no longer mistaken for idle models, model unloading is coordinated with in-flight work, and multimodal scoring accounts for media when sizing batches.

## v0.6.7 (2026-06-16)

### Features

- Added a 32K-token serving profile for Qwen3.6-27B on RTX PRO 6000. The base model configuration retains its 4K context window.

### Bug fixes

- Grammar-constrained Qwen3.5-4B requests use a non-speculative profile so structured-output constraints are enforced.
- Long model startups now use consistent readiness timeouts across the gateway, workers, and Helm configuration. Reapplying unchanged model configuration no longer needlessly unloads models.

### Performance improvements

- LightOnOCR processes multiple pages in bounded batches, preserving page order and handling different image sizes.

## v0.6.6 (2026-06-14)

Fixed false configuration mismatches between the configuration service and workers when models inherit profiles or belong to specific pools and bundles. Configuration checks also recover when previously missing bundle metadata becomes available.

## v0.6.5 (2026-06-13)

### Bug fixes

- Image-based reranking now transports Python SDK image inputs correctly and includes document images in the Qwen3-VL reranker's prompt.
- Structured generation correctly resolves JSON Schema references without discarding constraints beside a reference.
- SGLang model loading no longer blocks the server event loop, allowing health checks and other requests to remain responsive during startup.
- Configuration updates correctly account for pool ownership, replace stale snapshots, and stop advertising removed model configurations as ready.

### Breaking changes

- Provisioning responses now use HTTP `503` with retry information instead of HTTP `202`. The Python and TypeScript SDKs understand the updated response; direct API clients should handle the new status when waiting for capacity.

## v0.6.4 (2026-06-11)

Added an AKS Helm overlay with Azure Workload Identity support. Self-hosted clusters also recover worker health subscriptions after a stale NATS connection, and binary request data is preserved when passed from the sidecar to the inference worker.

## v0.6.3 (2026-06-10)

### Highlights

Chat requests can now combine text and images, while the model catalog gains more classification, extraction, and object-detection options.

### Features

- The gateway's OpenAI-compatible chat endpoint now accepts inline image data for vision-capable models while preserving text/image ordering.
- Added ModernBERT-base-zeroshot-v2.0 and BART-large-MNLI classification configurations, GLiNER2-large-v1 extraction, and OWLv2-large-patch14-ensemble object detection.
- Added Azure Blob support for model caching and large request payloads.

### Bug fixes

- Corrected image preprocessing and removed padding from document embeddings for `nvidia/llama-nemoretriever-colembed-3b-v1`.
- Workers are removed promptly from gateway discovery when they shut down, reducing routing to stale workers.

## v0.6.2 (2026-06-08)

Added three dense text-embedding models: `mixedbread-ai/mxbai-embed-large-v1`, `Snowflake/snowflake-arctic-embed-l-v2.0`, and `nomic-ai/modernbert-embed-base`.

Self-hosted startup is more reliable: the configuration service can serve health checks while NATS connects, single-profile bundles can scale from zero for requests without an explicit GPU selection, and CUDA images include the build tool needed for SGLang's first-use kernels. Qwen3-VL embedding models also accept and validate their configured output dimension.

## v0.6.1 (2026-06-07)

Added static, non-expiring queue pools in Helm, with startup validation for invalid pool settings. The default worker queue is again shared as `default`, so SDK requests that specify only a hardware profile route correctly; dedicated pools remain explicitly configurable.

## v0.6.0 (2026-06-07)

Queue routing and autoscaling now distinguish each pool, hardware profile, and model bundle, keeping work assigned to the intended worker group.

### Breaking changes

- Queue subjects now use `sie.work.{pool}.{machine_profile}.{bundle}.{model}`. Upgrade the gateway, sidecar, and Helm chart together; the previous subject format is not supported.
- Helm workers now default to their worker-group name as the queue pool. Set `workers.common.queuePool: "default"` explicitly to retain a shared queue.

## v0.5.0 (2026-06-04)

### Highlights

Self-hosted worker pools can now serve multiple bundles with separate replica limits, making it possible to scale embedding and generation workloads independently on the same machine profile.

### Features

- Added Granite Guardian 3.0 2B for content-safety verdicts, with a configurable verdict threshold. Added SQLCoder-7B-2 for completion-based SQL generation using its native prompt format.
- Added configurable `code`, `sql`, and `guard` model aliases and exposed matching capabilities in model metadata. The default `sql` alias uses Qwen3-4B-Instruct-2507, not SQLCoder.
- Added a separate gateway metrics listener for Prometheus scraping without opening inference endpoints to unauthenticated access.

### Bug fixes

- Florence-2 extraction now honors the supplied instruction.
- Guard-model verdict handling now keeps returned log probabilities consistent and rejects unsupported multi-candidate sampling.
- Helm rejects missing or invalid per-bundle replica limits during rendering.

### Breaking changes

- Move each pool's `bundle`, `minReplicas`, `maxReplicas`, `extraEnv`, and `imageBundle` settings into `workers.pools.<pool>.bundles.<bundle>`. The bundle name becomes the map key; `workers.common.bundle` is removed.
- Worker resource names change from `worker-<pool>` to `worker-<pool>-<bundle>`. Upgrades must explicitly remove obsolete StatefulSets, ScaledObjects, PodDisruptionBudgets, and image-prepull DaemonSets so old resources do not interfere with scaling or node drains.

## v0.4.2 (2026-06-03)

### Highlights

This release introduces the Rust worker sidecar for queued inference and expands document extraction and image-text model support.

### Features

- Added MinerU2.5-Pro-2604-1.2B for document OCR and Marqo fashionSigLIP for image-text embeddings. Docling now also accepts image inputs.
- Chat completions accept `min_tokens` and `chat_template_kwargs`; model profiles can supply default sampling settings.
- Added an FP8 serving profile for Qwen3.6-27B on RTX PRO 6000 and increased Qwen3-0.6B's configured context window to 4,096 tokens.
- Workers reconcile configuration changes after missed updates or reconnects.

### Bug fixes

- Kept generation dispatch separate from embedding, scoring, and extraction queues.
- Fixed `dense_dim` handling in CLIP and PyTorch embedding adapters and CUDA-cache cleanup in visual-document adapters.

### Breaking changes

- Cluster inference is now queue-only. Queue workers require the Rust worker sidecar and NATS JetStream; the Helm chart enables the sidecar by default. Custom deployments must include the sidecar alongside the Python inference worker.

## v0.4.1 (2026-05-28)

Added Qwen3.6-27B model support and updated the Linux GPU dependency stack to CUDA 12.9. Generation requests are now dispatched separately from shared inference queues.

## v0.4.0 (2026-05-27)

### Highlights

SIE now serves text generation alongside embeddings, reranking, and extraction, including streaming responses and structured output.

### Features

- Added Qwen3-0.6B, Qwen3-4B-Instruct-2507, and Qwen3.5-4B generation models through SGLang.
- Added a native generation API, OpenAI-compatible chat and legacy completions endpoints, and an initial gateway Responses API implementation. The Python and TypeScript SDKs expose generation options and streaming.
- Added multi-turn tool calls, multiple response candidates, log probabilities, seeded sampling, and per-request LoRA selection. JSON-schema, regex, and grammar-constrained output are available where supported by the selected model and backend.
- Added a browsable API reference at `/docs` and optional bundled certificate management with self-signed TLS for self-hosted clusters.

### Bug fixes

- Streaming now surfaces backpressure failures instead of silently dropping output chunks, and cancellation prevents duplicate generation attempts.
- Fixed decoding of base64 image inputs and included the system libraries needed by Docling in worker images.
- GPU-aware health checks detect unusable CUDA contexts so unhealthy workers can be taken out of service.

## v0.3.4 (2026-05-14)

### Features

- Python and TypeScript clients now expose `InputTooLongError` for extraction inputs that exceed model limits.
- Helm can use the model-cache bucket's `payloads` prefix for large inference payloads.

### Bug fixes

- Fixed gateway startup during concurrent configuration changes and made shared queue routing the default for workers.
- Relaxed the Python SDK's installation requirement to Python 3.12 or later, and removed unnecessary X11 dependencies from image-processing installations.

## v0.3.3 (2026-05-13)

### Highlights

Added ColQwen3 and Nemotron ColEmbed v2 for visual-document retrieval, with clearer failures for oversized extraction inputs and stalled model loading.

### Bug fixes

- GLiClass now enforces the configured overflow policy and returns `INPUT_TOO_LONG` with HTTP 400 instead of crashing on oversized inputs.
- Model loading now distinguishes stalled downloads from time spent loading downloaded weights and applies separate timeout bounds.
- Worker images now include the spatial-index library required by document extraction dependencies.

## v0.3.2 (2026-05-08)

### Features

- Enabled pairwise scoring for the supported ColBERT model variants.
- Added a Docling OCR profile, gateway OpenAPI discovery, configurable Kubernetes probe timing, cert-manager TLS support, and an optional S3-backed cluster model cache.

### Bug fixes

- Standardized gateway errors and health responses, preserved embedding timing headers, and fixed the scale-from-zero request path.
- Docling now reuses its converter and honors the selected device. PaddleOCR-VL generation now enables its key/value cache.
- Server wheels now include model and bundle configuration files, so installed packages can find their bundled defaults.

## v0.3.1 (2026-04-29)

Added BGE-M3 scoring with dense, sparse, ColBERT, and hybrid modes, plus Marqo e-commerce image-text embeddings. Failed model loads now enter an explicit failed state rather than remaining indefinitely in a loading state.

## v0.3.0 (2026-04-29)

### Highlights

Document extraction and multimodal retrieval expand substantially, while self-hosted clusters move to a Rust gateway with a dedicated configuration service.

### Features

- Added document inputs and structured extraction results across the server and SDKs, including Docling processing for PDF, DOCX, and HTML.
- Added GLM-OCR and PaddleOCR-VL-1.5; Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B; Qwen3-Reranker-0.6B and 4B; and SigLIP 2 image-text embeddings.
- Added GLiNER2, GLiNER-bi and Modern GLiNER-bi, Stablebridge token pruning and highlighting, and a ModernBERT-base embedding configuration.
- Added automatic GPU out-of-memory recovery and idle-model eviction, together with gateway and configuration-service metrics.

### Bug fixes

- Clients retry transient disconnects and capacity-related service errors without treating permanent connection failures as retryable.
- Improved propagation of model configuration changes and reporting of unknown or unroutable models.

### Breaking changes

- Self-hosted Helm configuration moves from `router` to `gateway` settings and adds a separate `config` service. Configuration writes belong to that service, not the inference gateway; review custom values and configuration clients when upgrading. The chart enables NATS JetStream queue routing by default.

## v0.2.0 (2026-04-17)

### Highlights

Added ModernBERT-based embedding models and LightOnOCR, along with startup model preloading and explicit concurrency control in the asynchronous Python client.

### Features

- Added GTE-ModernBERT-base, Snowflake Arctic Embed M v2.0, and IBM Granite English R2 embedding models, including the small variant.
- Added LightOnOCR-2-1B for OCR in the `transformers5` bundle.
- Added `max_concurrency` to `SIEAsyncClient` and Haystack-convention import aliases under `haystack_integrations`.
- Added anonymous usage telemetry, with opt-out through `SIE_TELEMETRY_DISABLED=true` or `DO_NOT_TRACK=1`.

### Bug fixes

- Model-affinity routing can spill requests to other workers instead of becoming stuck, and rejected requests now contribute to autoscaling demand.

### Breaking changes

- Worker startup no longer accepts `--model` to select models. Use `--preload` or `SIE_PRELOAD_MODELS` to load models at startup; otherwise models load on demand.

## v0.1.10 (2026-04-09)

### Highlights

Added LanceDB integrations for Python and TypeScript and a configuration-management API that distributes model changes to workers.

### Features

- Weaviate document enrichment now supports asynchronous processing, chunking, and streaming. LanceDB table enrichment processes batches incrementally without materializing the entire table.
- Added `get_model()` to the Python SDK and exposed queue-routing controls through Helm.

### Bug fixes

- Fixed queued score-response formatting, dead-letter routing, and reconnect handling.
- LlamaIndex embedding now handles `BytesIO` images, and Weaviate classification enrichment validates its configuration.

## v0.1.9 (2026-04-02)

Fixed Helm worker image tags to include the target platform and restored worker pool names to match machine profiles.

## v0.1.8 (2026-04-01)

Fixed duplicated platform suffixes in Helm worker image tags.

## v0.1.7 (2026-04-01)

### Highlights

Added Qdrant and Weaviate integrations and made self-hosted installation more complete through the Helm chart.

### Features

- Qdrant integration supports native sparse vectors; Weaviate integration supports the v4 client.
- ColBERT supports configurable document-length limits and custom prefix tokens.
- Pool creation accepts minimum worker counts and bundle selection. SDK/server version negotiation reports incompatible versions, and the Python SDK waits for capacity by default with a 900-second timeout.
- Helm now manages service accounts and model-access secrets, offers bundled autoscaling and monitoring components, and can pre-pull worker images onto GPU nodes.

### Bug fixes

- Corrected Qwen3 embedding attention behavior and LoRA-layer handling that could affect embedding results.
- Fixed asynchronous-client initialization outside a running event loop and extended pool leases to tolerate rolling upgrades.

### Breaking changes

- AWS and GCP Terraform deployments now separate cluster infrastructure from SIE application installation. Use Helm for the SIE application and review resource ownership before upgrading existing Terraform-managed installations.

## v0.1.6 (2026-03-12)

### Features

- Added Matryoshka embedding truncation for ColBERT.

### Bug fixes

- Fixed loading and configuration for NV-Embed-v2, Stella, BGE-M3, and instruction-based embedding models.
- Fixed ColBERT encoding on non-CUDA devices by selecting the native execution path.
- Aligned synchronous and asynchronous `encode()` and `score()` behavior. Malformed inference inputs now receive validation errors instead of server errors.
- Fixed spot-GPU resolution for autoscaling and increased default CPU-worker memory limits for the expanded bundle.

### Breaking changes

- The standalone `florence2` and `gliner` bundles are removed. Use the `default` bundle, which now includes Florence-2, GLiNER, GLiREL, and GLiClass dependencies.

## v0.1.5 (2026-02-27)

Added GLiNER v2.5 small, medium, and large models, GLiClass large models, and DeBERTa-based NLI classification. The gateway now streams request and response bodies, with corrected response headers for streaming.

## v0.1.4 (2026-02-27)

No user-facing changes.

## v0.1.3 (2026-02-26)

No user-facing changes.

## v0.1.2 (2026-02-26)

No user-facing changes.

## v0.1.1 (2026-02-26)

No user-facing changes.

## v0.1.0 (2026-02-26)

### Features

- Added structured gateway request logs and an `X-SIE-Worker` response header to identify the serving worker.

### Bug fixes

- Removed ColBERT's blanket CUDA-only model-loading restriction.
- GLiClass and NLI classification now populate `classifications` results correctly, and entity extraction handles typed dictionary results consistently.
- Corrected model-name resolution and bundle registration for classification models.

### Breaking changes

- Model configurations no longer accept per-model `dependencies`; adapter dependencies are defined by bundles. The `DEPENDENCY_CONFLICT` error and its HTTP 409 responses are removed. This does not remove HTTP 409 responses for incompatible bundle selections.
