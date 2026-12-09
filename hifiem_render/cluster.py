"""Dask clients: Janelia LSF workers through ClusterWrap, or a local cluster for tests."""
from contextlib import contextmanager


def cluster_kwargs(bill_to, max_workers, walltime, ncpus=4):
    # threads=1: one task per worker at a time; numpy/scipy use the worker's ncpus
    return dict(ncpus=ncpus, processes=1, threads=1, min_workers=1, max_workers=max_workers,
                walltime=walltime, project=bill_to)


@contextmanager
def lsf_client(bill_to, max_workers, walltime, ncpus=4):
    from ClusterWrap.clusters import janelia_lsf_cluster
    with janelia_lsf_cluster(**cluster_kwargs(bill_to, max_workers, walltime, ncpus)) as c:
        print(c.client.cluster.job_script(), flush=True)  # the worker bsub header, for the log
        yield c.client


@contextmanager
def local_client(n_workers=2):
    from distributed import Client, LocalCluster
    with LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=False, dashboard_address=None) as lc:
        with Client(lc) as client:
            yield client


def gather_all(client, futures):
    """futures: {future: item}. Returns [(item, result)], with errors as {"status": "error", "error": ...}."""
    from distributed import as_completed
    out = []
    for fut in as_completed(list(futures)):
        if fut.status == "error":
            out.append((futures[fut], {"status": "error", "error": repr(fut.exception())}))
        else:
            out.append((futures[fut], fut.result()))
    return out
