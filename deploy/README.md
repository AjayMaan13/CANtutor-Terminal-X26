# Export workers on Kubernetes

The backend queues exports in Redis; KEDA adds export workers while jobs are waiting and removes
them when the queue is empty. Tried on a local [kind](https://kind.sigs.k8s.io) cluster.

```bash
kind create cluster --name cut
docker build -t cut-backend:local backend
kind load docker-image cut-backend:local --name cut
helm repo add kedacore https://kedacore.github.io/charts
helm install keda kedacore/keda --namespace keda --create-namespace --wait
kubectl apply -f deploy/kubernetes.yaml -f deploy/keda.yaml
```

Watch it scale: `kubectl -n cut get pods --watch`. Time it: `python3 bench/k8s_scaling.py`.
Remove everything: `kind delete cluster --name cut`.

## Measured

`python3 bench/k8s_scaling.py`, 8 exports of a 30 s 720p clip on kind (Apple M1, Docker VM with 8 CPUs and
4 GB), each worker limited to 1 CPU:

| Most workers | Batch time | Replicas over the batch |
|---|---|---|
| 1 | 673 s | 0, 1, 0 |
| 4 | 393 s | 0, 1, 4, 1, 0 |

Four workers were 1.7 times as fast, not 4. The comparison is between capped workers: one uncapped ffmpeg
already uses every core of a single machine (see `bench/queue_bench.py`).

KEDA counts only waiting jobs, so it starts removing workers while the last exports are still running. They
finish because RQ completes its current job when asked to stop and the pod is allowed 1900 s to do it.

This is a local setup, not a production one: there is no ingress, Redis has no password, and the
shared disk works only because the cluster has one node.
