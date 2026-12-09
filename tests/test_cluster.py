from hifiem_render.cluster import cluster_kwargs, local_client, gather_all


def test_cluster_kwargs():
    k = cluster_kwargs("fibsem", 50, "7:59")
    assert k == dict(ncpus=4, processes=1, threads=1, min_workers=1, max_workers=50, walltime="7:59", project="fibsem")


def boom(x):
    if x == 2:
        raise ValueError("bad")
    return {"status": "done", "x": x}


def test_gather_all_collects_errors():
    with local_client(2) as client:
        futs = {client.submit(boom, i, pure=False): i for i in range(4)}
        res = dict(gather_all(client, futs))
    assert res[1] == {"status": "done", "x": 1}
    assert res[2]["status"] == "error" and "bad" in res[2]["error"]
