# Multi-region deployment on AWS

Run SIE in several AWS regions so that callers in each region get inference
from a cluster in the same region. This guide uses the
[`sie-cluster` Helm chart](../deploy/helm/sie-cluster/) and the
[`terraform-aws-sie`](https://github.com/superlinked/terraform-aws-sie) module.

SIE has no multi-region control plane. Each cluster has its own gateway,
sie-config, NATS, worker pools, and object-storage bucket for the model cache
and the payload store, and shares no state with clusters in other regions.
Regions stay consistent because you deploy the same pinned inputs to each of
them, not because they synchronize.

```text
   caller VPCs, eu-central-1             caller VPCs, us-east-1
             │                                     │
   peering / TGW / PrivateLink           peering / TGW / PrivateLink
             ▼                                     ▼
 ┌─────────────────────────────┐     ┌─────────────────────────────┐
 │ eu-central-1                │     │ us-east-1                   │
 │ internal NLB ─▶ gateway     │     │ internal NLB ─▶ gateway     │
 │ sie-config · NATS · workers │     │ sie-config · NATS · workers │
 │ S3: /models, /payloads      │     │ S3: /models, /payloads      │
 └─────────────────────────────┘     └─────────────────────────────┘
```

## 1. One cluster per region

### Terraform

Give each region its own Terraform root configuration and state, for example
one directory per region that calls the module, as
[`examples/dev-g6-spot`](https://github.com/superlinked/terraform-aws-sie/tree/main/examples/dev-g6-spot)
does. The module configures its own `kubernetes` and `helm` providers from the
cluster it creates, so it cannot be called with `for_each` or `count`. Separate
states also keep a failed apply in one region from blocking the others.

Set these inputs per region:

| Input | Per-region value |
| --- | --- |
| `aws_region` | The region, for example `eu-central-1`. Configure the `aws` provider with the same region. |
| `project_name` | A distinct name, for example `sie-euc1` and `sie-use1`. It names the EKS cluster, the IAM roles and other resources. IAM is account-wide, not regional, so a distinct name per region keeps every name derived from it unique. |
| `vpc_cidr` | A distinct, non-overlapping range, for example `10.20.0.0/16` and `10.30.0.0/16`. VPC peering and Transit Gateway cannot route between overlapping ranges, so it must also not overlap the caller VPCs. The default is `10.0.0.0/16` in every region. |
| `gpu_instance_type` or `gpu_node_groups` | Instance types offered in that region (see [section 6](#6-instance-types-missing-from-a-region)). |
| `api_server_authorized_ip_ranges` or `enable_private_endpoint` | The Kubernetes API access mode, which the module requires you to choose. |

Keep `create_model_cache = true` (the default). The module then creates an S3
bucket in the same region, and the chart uses it for the model cache
(`/models`) and the payload store (`/payloads`, for work items above 1 MB), so
request payloads stay in the region that serves them.

Pin the module `version` and use the same version in every region.

### Helm

Install the chart in each region with the same pinned chart version, the
values file from the matching release tag, and the same values files and
`--set` options, apart from the per-region values that the module outputs
(workload identity role and cache bucket) and the gateway Service settings in
[section 2](#2-expose-the-gateway-on-an-internal-nlb). For one region:

```bash
set -euo pipefail
SIE_CHART_VERSION=<reviewed-chart-version>   # the same in every region

# From that region's Terraform directory
$(terraform output -raw kubectl_config_command)

helm upgrade --install sie-cluster oci://ghcr.io/superlinked/charts/sie-cluster \
  --version "$SIE_CHART_VERSION" \
  -f "https://raw.githubusercontent.com/superlinked/sie/v${SIE_CHART_VERSION}/deploy/helm/sie-cluster/values-aws.yaml" \
  -f values-common.yaml \
  -f values-eu-central-1.yaml \
  --namespace sie --create-namespace \
  --set serviceAccount.annotations."eks\.amazonaws\.com/role-arn"="$(terraform output -raw sie_irsa_role_arn)" \
  --set workers.common.clusterCache.enabled=true \
  --set workers.common.clusterCache.url="$(terraform output -raw model_cache_bucket_url)"
```

`values-common.yaml` holds what must match across regions, such as the worker
pools and bundles and the gateway auth mode. `values-<region>.yaml` holds what
differs, such as the load balancer's certificate ARN and security group,
scaling bounds sized for that region's load, and any `upstreams`. The chart version also
fixes the default image tags (`appVersion`), and with them the model catalog
built into the images. Do not use `latest` tags or the `main` values file for a
multi-region deployment: they can change between the install in one region and
the next.

### The same model set in every region

Models added at runtime live in each cluster's own sie-config. Write the same
model configs to every region (`POST /v1/configs/models` to that region's
sie-config with that region's admin token; sie-config is `ClusterIP` only, so
reach it with `kubectl port-forward`; see
[sie-config tokens](../deploy/helm/sie-cluster/README.md#sie-config-tokens)),
then compare `GET /v1/configs/models` on each region's gateway, with a client
token for that gateway. Populate each
region's model cache bucket with the same snapshots, or let workers fall back
to the Hugging Face Hub on a cache miss (see
[Cluster model cache](../deploy/helm/sie-cluster/README.md#cluster-model-cache)).

Pools created through the gateway's pool API also belong to one cluster.
Create them in every region that should hold that capacity. With gateway token
auth, creating, renewing and deleting a pool also needs the gateway admin token
(`gateway.auth.adminTokenSecretName`, in the example below); see
[Gateway admin token](../deploy/helm/sie-cluster/README.md#gateway-admin-token).

## 2. Expose the gateway on an internal NLB

The gateway Service is `ClusterIP` by default. To reach it from other VPCs,
make it a `LoadBalancer` Service that the
[AWS Load Balancer Controller](https://docs.aws.amazon.com/eks/latest/userguide/aws-load-balancer-controller.html)
turns into an internal Network Load Balancer. The Terraform module does not
install the controller; install it in each cluster first. IAM policy and role
names are unique per AWS account, not per region, so for a second cluster in the
same account either reuse the controller's IAM policy or create one under another
name, and give each cluster its own role. The module already
tags its private subnets with `kubernetes.io/role/internal-elb: 1`, which the
controller uses to place internal load balancers.

Create the namespace and the gateway's token Secrets before installing, in each
region. The client Secret holds comma-separated tokens (see
[Gateway token](../deploy/helm/sie-cluster/README.md#gateway-token)); the
admin Secret holds the token for the pool and admin routes; keep it separate
from the client tokens and from the sie-config tokens:

```bash
kubectl create namespace sie
read -rsp "Gateway client tokens (comma-separated): " SIE_TOKENS; echo
kubectl create secret generic sie-gateway-tokens -n sie \
  --from-literal=SIE_AUTH_TOKEN="$SIE_TOKENS"
read -rsp "Gateway admin token: " SIE_GATEWAY_ADMIN; echo
kubectl create secret generic sie-gateway-admin-token -n sie \
  --from-literal=SIE_ADMIN_TOKEN="$SIE_GATEWAY_ADMIN"
unset SIE_TOKENS SIE_GATEWAY_ADMIN
```

`gateway.auth.mode: token` is the chart's default from 0.14.0, and stays explicit
below so that older chart versions behave the same. With `tokenSecretName` set,
the chart uses your Secret and generates no gateway token.

The chart passes `gateway.service.annotations` to the Service unchanged. In
`values-<region>.yaml`:

```yaml
gateway:
  auth:
    mode: token
    tokenSecretName: sie-gateway-tokens
    adminTokenSecretName: sie-gateway-admin-token
  service:
    type: LoadBalancer
    # The NLB terminates TLS; the NLB-to-gateway hop is plain HTTP.
    allowPlaintext: true
    annotations:
      service.beta.kubernetes.io/aws-load-balancer-type: external
      service.beta.kubernetes.io/aws-load-balancer-scheme: internal
      service.beta.kubernetes.io/aws-load-balancer-nlb-target-type: ip
      service.beta.kubernetes.io/aws-load-balancer-attributes: load_balancing.cross_zone.enabled=true
      service.beta.kubernetes.io/aws-load-balancer-ssl-cert: arn:aws:acm:eu-central-1:<account>:certificate/<id>
      service.beta.kubernetes.io/aws-load-balancer-ssl-ports: "8080"
      service.beta.kubernetes.io/aws-load-balancer-healthcheck-protocol: http
      service.beta.kubernetes.io/aws-load-balancer-healthcheck-path: /readyz
      service.beta.kubernetes.io/aws-load-balancer-security-groups: sg-<id>
      service.beta.kubernetes.io/aws-load-balancer-manage-backend-security-group-rules: "true"
```

- `aws-load-balancer-type: external` hands the Service to the AWS Load
  Balancer Controller instead of the legacy cloud-provider controller, and
  `aws-load-balancer-scheme: internal` gives the NLB private addresses only.
  The controller reads these annotations when it creates the load balancer;
  to change them later, delete and recreate the Service.
- `load_balancing.cross_zone.enabled=true` lets the NLB reach the gateways from
  every zone. An NLB has an address in each zone and by default sends traffic only
  to targets in the same one. When a zone loses its last gateway, callers that
  still use that zone's address fail until they look the name up again. Traffic
  between zones is charged.
- The chart refuses a `LoadBalancer` gateway Service unless the gateway
  requires a token or `gateway.service.allowUnauthenticated=true` is set, and
  unless `gateway.service.allowPlaintext=true` acknowledges that the gateway
  serves plain HTTP (see
  [Authentication and TLS requirements](../deploy/helm/sie-cluster/README.md#authentication-and-tls-requirements)).
  Keep token auth on: an internal NLB is reachable from every network routed
  to it.
- `aws-load-balancer-ssl-cert` and `aws-load-balancer-ssl-ports` make the
  NLB listener on the Service port (`gateway.service.port`, default `8080`)
  terminate TLS with an ACM certificate, which encrypts traffic between callers
  and the NLB. The hop from the NLB to the gateway pods inside the cluster VPC
  stays plain HTTP, tokens included; `gateway.service.allowPlaintext=true`
  acknowledges that hop. Name the certificate after the private DNS name callers use, for
  example `sie.eu-central-1.example.com`, and point that name at the NLB with
  a record in a Route 53 private hosted zone associated with the caller VPCs.
- The health check calls the gateway's `/readyz`, which needs no token and
  passes once the gateway holds a complete catalog snapshot.
- `aws-load-balancer-security-groups` names a security group you create in
  the cluster VPC whose inbound rules admit only the caller ranges on the
  listener port (`8080`); keep its default outbound rule, which the health
  checks need. `aws-load-balancer-manage-backend-security-group-rules` lets
  the controller admit the NLB to the gateway pods. Do not rely on
  `load-balancer-source-ranges` with these IP targets: the controller ignores
  it unless client IP preservation is on, which is off by default for IP
  targets, and its own security group then admits `0.0.0.0/0`.

See the controller's
[Service annotations](https://kubernetes-sigs.github.io/aws-load-balancer-controller/latest/guide/service/annotations/)
for the full list.

### Gateway rollouts behind the NLB

An NLB needs longer to start sending traffic to a new gateway pod than Kubernetes
needs to call it ready, and it keeps sending new connections to a removed pod for
a while. With the defaults, a restart or an upgrade can therefore replace every
gateway before the NLB uses the new ones, and requests fail in between. Set both
of these before you install the chart:

- Label the namespace, so that the controller adds its
  [pod readiness gate](https://kubernetes-sigs.github.io/aws-load-balancer-controller/latest/deploy/pod_readiness_gate/)
  to new pods. A gateway pod then counts as ready only once the NLB reports it
  healthy, and the rollout waits for that:

  ```bash
  kubectl label namespace sie elbv2.k8s.aws/pod-readiness-gate-inject=enabled
  ```

  The controller adds the gate when a pod is created, and only once its
  `TargetGroupBinding` for the Service exists. The pods of the first install can
  therefore lack it. That does not affect later rollouts, which depend on the gate
  of the new pods. By default, pods are also created without the gate while the
  controller's webhook is unavailable. Before a rollout, check that the controller
  is running. During it, check the `READINESS GATES` column for the new pods:

  ```bash
  kubectl -n sie get pods -l app.kubernetes.io/component=gateway -o wide
  ```
- Keep a removed gateway serving for longer than the default 10 seconds, in
  `values-common.yaml`:

  ```yaml
  gateway:
    drain:
      preStopSleepSeconds: 90
  ```

  Pods that are already running keep their old delay, so the rollout that
  introduces this value can still fail some requests.

Give the worker sidecars
[their own token](../deploy/helm/sie-cluster/README.md#separate-worker-sidecar-token)
as well. You can then rotate a caller's token by restarting only the gateways,
without restarting the workers and loading their models again.

### Reaching the NLB from caller VPCs

- **VPC peering** connects two VPCs, in the same region or in different
  regions. Peering is not transitive and needs non-overlapping CIDRs; add
  routes in both VPCs and admit the caller range in the NLB's security group.
- **AWS Transit Gateway** connects many VPCs and on-premises networks through
  one hub per region; Transit Gateway peering attachments connect hubs in
  different regions. It also needs non-overlapping CIDRs.
- **AWS PrivateLink** publishes the NLB as a VPC endpoint service, and each
  caller VPC creates an interface endpoint to it. Traffic flows only from
  caller to service, and the CIDRs may overlap. The controller does not create
  the endpoint service; create it for the NLB with Terraform or the AWS CLI.
  The NLB's security group applies to PrivateLink traffic by default, with the
  caller's private address as the source, so admit those ranges too. A caller
  VPC that reaches the region only through PrivateLink cannot reach the NLB's
  own addresses: give it a private hosted zone of its own in which the
  regional name is an alias of its interface endpoint's DNS name.

### A public endpoint is optional

Callers outside AWS can reach a region through the chart's Ingress with gateway
auth and TLS (see [Ingress](../deploy/helm/sie-cluster/README.md#ingress)), or
through AWS Global Accelerator in front of the internal NLBs (see
[section 4](#4-failover-between-regions)). Both are in addition to the internal
endpoint.

## 3. Callers use their own region's endpoint

Configure each caller with the endpoint of the region it runs in:

```python
import os

from sie_sdk import SIEClient

# For example SIE_BASE_URL=https://sie.eu-central-1.example.com:8080
client = SIEClient(os.environ["SIE_BASE_URL"], api_key=os.environ["SIE_API_KEY"])
```

`SIE_API_KEY` is one of the client tokens in that region's Secret; the gateway
answers `401` without one. Each region's gateway accepts only the tokens in its
own Secret. A caller that
may be sent to another region during failover needs a token that region also
accepts: list the same caller tokens in each region's `sie-gateway-tokens`
Secret, or give the caller one token per region.

## 4. Failover between regions

Failover is optional. Choose it per caller: a caller that fails over sends its
request content to another region (see
[Data leaves the region on failover](#data-leaves-the-region-on-failover)).

### Route 53

Create the regional names in a Route 53 private hosted zone associated with
the caller VPCs, and a shared name, for example `sie.example.com`, with
failover records (a primary and a secondary region) or latency records (one per
region). Private hosted zones support both routing policies and health checks
on them. Every caller VPC that can resolve the shared name must reach every
region the name can return, through peering, Transit Gateway or a PrivateLink
endpoint in each region, and each region's NLB security group must admit
those callers. Otherwise failover returns an address the caller cannot reach.
Records seen by peered or Transit Gateway callers target each region's NLB;
records seen by PrivateLink callers, in their own hosted zone, target their
interface endpoint for each region. An interface endpoint for another region's
service uses PrivateLink cross-Region access: the endpoint service must list
the caller's region as a supported Region, and the IAM principals that
configure the service and create the endpoint need the `vpce:AllowMultiRegion`
permission, which no principal has by default. See
[Cross-Region access](https://docs.aws.amazon.com/vpc/latest/privatelink/privatelink-share-your-services.html#endpoint-service-cross-region).

Route 53's public health checkers run outside your VPCs and cannot reach an
internal NLB. Use a health check of type `CLOUDWATCH_METRIC` instead, or a
private-endpoint health check (`EndpointType: PRIVATE` with a health check
source in the VPC) over HTTPS on the TLS listener port (`8080`) against the
gateway's `/readyz`; admit the health check source's addresses in the NLB's
security group, separately from the caller ranges. For the CloudWatch
variant, alarm for example on the NLB target group's `HealthyHostCount`
(namespace `AWS/NetworkELB`) falling below 1. The metric can stop reporting when no
targets are registered, for example when every gateway pod is gone, so set the
alarm to treat missing data as breaching and the health check's
`InsufficientDataHealthStatus` to `Unhealthy`, not `LastKnownStatus`, which
would keep the region selected. See
[Configuring failover in a private hosted zone](https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover-private-hosted-zones.html).

The TLS certificate on each NLB must also cover the shared name, because
callers that resolve `sie.example.com` connect with that name.

DNS failover takes effect as caller resolvers expire the record's TTL; keep it
short. An alias record to an NLB always has a TTL of 60 seconds. For a shorter
one, make the shared name a CNAME to the NLB's DNS name and set the TTL
yourself, for example 15 seconds.

A client that keeps connections open continues to use them until they close, so
it stays on the old region both when that region fails without closing them and
after it has recovered. `SIEClient` keeps connections open. In a long-running
caller, replace the client regularly, for example every 30 seconds: create a new
one for new requests and close the old one when its requests have finished.
Closing a client also ends the lease renewal of the pools it created with
`create_pool`, so keep a separate long-lived client for those, and give it the
regional name of the region that holds the pools, not the shared name.

### AWS Global Accelerator

Global Accelerator gives callers static anycast IP addresses on the public
internet and routes each connection to a healthy endpoint group, by default the
one nearest the caller. Its endpoints can be internal NLBs, so the gateways keep
private addresses; the VPC that holds an internal endpoint needs an internet
gateway attached, which the Terraform module's VPC has. Because the accelerator
is reachable from the internet, treat it as a public endpoint: keep gateway
token auth on and terminate TLS on the NLB as above. The NLB's security group
must also admit the accelerator's traffic, whose source is the client's public
address when client IP preservation is on, and an address owned by Global
Accelerator otherwise. Admitting public sources leaves the gateway token and
the NLB's TLS as the only access control on that listener; to keep the
internal listener limited to caller ranges, put the accelerator in front of a
separate load balancer, such as the one of the ingress controller that serves
the chart's Ingress. See
[endpoint requirements](https://docs.aws.amazon.com/global-accelerator/latest/dg/about-endpoints-caveats.html).

### What a health check sees

A check of `/readyz` sees the gateway, not the GPU workers behind it. It moves
traffic when a region or all of its gateways are unreachable. It does not when
the region's last GPU node is lost, a worker is restarting or a model is still
loading: the region stays selected and its requests fail until a worker serves
again. A replacement GPU node can take many minutes, or longer when the region
has no free capacity for its instance type.

The same holds for a region whose worker pool has scaled to zero. It passes, and
answers a request with `503` and `X-SIE-Error-Code: PROVISIONING` until a GPU
node and worker start, which takes minutes (see
[Cold Start Expectations](../deploy/helm/sie-cluster/README.md#cold-start-expectations)).
If a region must absorb another region's traffic at once, keep `minReplicas` at
1 or more for the critical bundles there, and size `maxReplicas` and the GPU
node group maximum for both regions' load.

### A health check that includes the GPU

To move traffic when a region cannot answer, check it with a real request. Run a
small service in each region that sends one request every few seconds through
the region's own NLB, and point the Route 53 health check at that service
instead of `/readyz`:

```python
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sie_sdk import SIEClient

MODEL = os.environ["SIE_MODEL"]  # the model id or alias that callers use
GPU = os.environ.get("SIE_GPU")  # the gpu value that callers send, if any
TIMEOUT_S = 2
healthy = False


def watch() -> None:
    global healthy
    client = SIEClient(
        os.environ["SIE_BASE_URL"],
        api_key=os.environ["SIE_API_KEY"],
        gpu=GPU,
        timeout_s=TIMEOUT_S,
        remote="forbid",
    )
    good = bad = 0
    while True:
        try:
            client.encode(
                MODEL,
                {"text": "health check"},
                wait_for_capacity=False,
                provision_timeout_s=TIMEOUT_S,
                max_oom_retries=0,
            )
            good, bad = good + 1, 0
        except Exception as error:
            good, bad = 0, bad + 1
            print(f"check failed: {type(error).__name__}: {error}", flush=True)
        if bad >= 3:
            healthy = False
        elif good >= 10:
            healthy = True
        time.sleep(2)


class Health(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        ok = self.path == "/livez" or (self.path == "/healthz" and healthy)
        self.send_response(200 if ok else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()


threading.Thread(target=watch, daemon=True).start()
ThreadingHTTPServer(("", 8081), Health).serve_forever()
```

- Send the kind of request your callers send: `score`, `extract` or `generate`
  in place of `encode`. Set `TIMEOUT_S` above the model's normal latency under
  load. A timeout that is too short takes a busy region out of service and moves
  its load to the other one. `extract` can return a result that carries an
  `error` instead of raising; count that as a failure too.
- Set `SIE_GPU` to the `gpu` value your callers send, including the pool, for
  example `surge/l4`. Without it another machine profile can answer the check
  while callers of that profile get `PROVISIONING`. For callers that use a pool
  without a machine profile, set it to the pool's name and a slash, for example
  `surge/`. Do not pass `pool=` to this client: the SDK then creates the pool
  first, which needs the admin token.
- If callers depend on several profiles, run one check for each, and combine them
  in a Route 53 health check of type `CALCULATED` that requires all of them.
  Attach that one to the region's record.
- `remote="forbid"` keeps a [remote upstream](../packages/sie_server/REMOTE_BACKENDS.md)
  from answering for a region that has lost its GPU. Leave it out if your callers
  accept remote answers.
- Expose the service through its own internal NLB. Use `/livez` for that NLB's
  target health check and `/healthz` for a private-endpoint health check in
  Route 53. With a `CLOUDWATCH_METRIC` health check, use `/healthz` as the target
  health check instead and alarm on the `HealthyHostCount` of this NLB, not the
  gateway's.
- `SIE_BASE_URL` is the regional name, never the shared one. With the shared name
  the check of a failed region would pass through the other region.
- The service marks a region healthy again only after ten answers in a row, so a
  recovering region does not take its traffic back on its first answer.
- The requests count as traffic, so do not expect a lane that is checked this way
  to scale to zero.
- When the health checks of all regions fail, Route 53 treats every record as
  healthy and answers as if there were no health checks.

Requests in flight when a region fails are not moved; the caller retries them.

### Data leaves the region on failover

Failover sends the caller's inputs (text, images, documents) to the other
region, which processes them there, and offloads work items above 1 MB to that
region's payload store bucket. If a caller's data must stay in its region, do
not give that caller a failover route: use only the regional name, and do not
put it behind a shared failover or latency record or an accelerator.

## 5. Rolling out a new model version region by region

Treat each region as a separate release: change one region, verify it, then
continue with the next. While regions differ, a caller that fails over can be
served by a different model version than its home region, so finish a
roll-out promptly or hold failover during it. Publish and roll back a model
version in each region with
[Publish a model version and roll it back](model-version-rollout.md), which
switches one cluster's public model name at a time; its
[Rolling out across clusters and regions](model-version-rollout.md#rolling-out-across-clusters-and-regions)
section gives the order.

Upgrade the chart region by region as well, with the same pinned chart version
and values in each, following
[Upgrading SIE](https://github.com/superlinked/terraform-aws-sie#upgrading-sie).

## 6. Instance types missing from a region

Not every GPU instance type is offered in every region, and offerings change
over time. The rule: when a model needs an instance type that a caller's region
does not offer, serve that model from the nearest region that does, rather than
from a different GPU in the caller's region.

Check where a type is offered before choosing regions and machine profiles:

```bash
# Availability zones of one region that offer the type
aws ec2 describe-instance-type-offerings --region eu-central-1 \
  --location-type availability-zone \
  --filters Name=instance-type,Values=g6e.xlarge \
  --query 'InstanceTypeOfferings[].Location' --output text

# Every enabled region that offers the type
for region in $(aws ec2 describe-regions --query 'Regions[].RegionName' --output text); do
  aws ec2 describe-instance-type-offerings --region "$region" \
    --filters Name=instance-type,Values=g6e.xlarge \
    --query 'InstanceTypeOfferings[].Location' --output text
done
```

An offering does not guarantee capacity: also check your EC2 service quota for
the instance family in that region. The Terraform module runs the same
offering check and fails the plan when no availability zone in the region
offers a requested type. `values-aws.yaml` defines the `l40s` (g6e) and
`rtx-pro-6000` (g7e) machine profiles; see
[AWS GPU machine profiles](../deploy/helm/sie-cluster/README.md#aws-gpu-machine-profiles).

There are two ways to serve such a model from another region:

- **Callers use that region's endpoint for the model.** Configure a second
  `SIEClient` with the other region's endpoint and a token it accepts, and use
  it for that model only.
- **The local gateway forwards to the other region.** Give the local cluster a
  remote-backed config for the model whose `sie` upstream is the other
  region's gateway, so callers keep using their own region's endpoint. Remote
  profiles run on the chart's `remote` worker lane; see
  [Remote backends](../deploy/helm/sie-cluster/README.md#remote-backends) for
  the chart values and
  [REMOTE_BACKENDS.md](../packages/sie_server/REMOTE_BACKENDS.md) for the
  model config and the supported operations. The upstream `base_url` must be
  `https` with a certificate from a public CA, such as an ACM public
  certificate on the other region's NLB. Its credential is a token the other
  region's gateway accepts, in a Secret you create. The remote lane's egress
  NetworkPolicy blocks private address ranges, so admit the address range and
  port the upstream name resolves to with
  `workers.remote.networkPolicy.extraEgress`: the other region's NLB range
  over peering or Transit Gateway, or the local interface endpoint's addresses
  over PrivateLink. Admit this cluster's VPC range in the other region's NLB
  security group.

Either way, that model's requests and data cross regions. A caller that must
not send data to a remote upstream can pass `SIEClient(..., remote="forbid")`;
a model served only remotely then answers `400` instead of forwarding.
