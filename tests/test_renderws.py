import pytest
from hifiem_render import renderws

CFG = {"BASE_DATA_URL": "http://h:1/render-ws/v1", "WRITE_BASE_DATA_URL": "http://w:2/render-ws/v1", "RENDER_OWNER": "fibsem", "RENDER_PROJECT": "jrc_euplotes_2"}
SPEC = {"tileId": "t", "mipmapLevels": {"0": {
    "imageUrl": "file:///nrs/a/b.png",
    "maskUrl": "mask://outside-box?minX=100&minY=0&maxX=10833&maxY=7500&width=10833&height=7500"}}}


def test_urls(monkeypatch):
    seen = []
    monkeypatch.setattr(renderws, "_get", lambda url: seen.append(url) or [1.0])
    renderws.z_values(CFG, "s", 5750, 6250)
    renderws.tile_specs(CFG, "s", 6000.0)
    renderws.tile_ids(CFG, "s", 5750, 6250)
    assert seen == ["http://h:1/render-ws/v1/owner/fibsem/project/jrc_euplotes_2/stack/s/zValues?minZ=5750&maxZ=6250",
                    "http://h:1/render-ws/v1/owner/fibsem/project/jrc_euplotes_2/stack/s/z/6000.0/tile-specs",
                    "http://h:1/render-ws/v1/owner/fibsem/project/jrc_euplotes_2/stack/s/tileIds?minZ=5750&maxZ=6250"]


def test_set_state_uses_java_stack_client(monkeypatch):
    seen = []
    monkeypatch.setenv("LSB_JOBINDEX", "0")
    monkeypatch.setattr(renderws.subprocess, "run", lambda cmd, check, env: seen.append((cmd, check)) or envs.append(env))
    envs = []
    renderws.set_state(CFG, "s", "COMPLETE")
    assert "LSB_JOBINDEX" not in envs[0]
    assert seen == [([renderws.RUN_WS_CLIENT, "1G", "org.janelia.render.client.StackClient",
                      "--baseDataUrl", "http://w:2/render-ws/v1", "--owner", "fibsem", "--project", "jrc_euplotes_2",
                      "--stack", "s", "--action", "SET_STATE", "--stackState", "COMPLETE"], True)]


def test_tile_fields():
    assert renderws.tile_image_path(SPEC) == "/nrs/a/b.png"
    assert renderws.mask_min_x(SPEC) == 100
    plain = {"mipmapLevels": {"0": {"imageUrl": "/nrs/c.png"}}}
    assert renderws.tile_image_path(plain) == "/nrs/c.png"
    assert renderws.mask_min_x(plain) == 0


@pytest.mark.network
def test_live_read_only():
    cfg = dict(CFG, BASE_DATA_URL="http://renderer.int.janelia.org:8080/render-ws/v1")
    assert renderws.z_values(cfg, "v1_acquire_align_16bit", 5750, 5753) == [5750.0, 5751.0, 5752.0, 5753.0]
    assert renderws.stack_state(cfg, "v1_acquire_align_16bit") == "COMPLETE"
    spec = renderws.tile_specs(cfg, "v1_acquire_align_16bit", 6000.0)[0]
    assert renderws.mask_min_x(spec) == 100


def test_stack_exists(monkeypatch):
    import urllib.error
    def get_ok(url):
        return {"state": "LOADING"}
    monkeypatch.setattr(renderws, "_get", get_ok)
    assert renderws.stack_exists(CFG, "s") is True
    for code in (400, 404):
        def get_err(url, code=code):
            raise urllib.error.HTTPError(url, code, "x", {}, None)
        monkeypatch.setattr(renderws, "_get", get_err)
        assert renderws.stack_exists(CFG, "s") is False
    def get_500(url):
        raise urllib.error.HTTPError(url, 500, "x", {}, None)
    monkeypatch.setattr(renderws, "_get", get_500)
    with pytest.raises(urllib.error.HTTPError):
        renderws.stack_exists(CFG, "s")


def test_all_z_values_url(monkeypatch):
    seen = []
    monkeypatch.setattr(renderws, "_get", lambda url: seen.append(url) or [1.0, 2.0])
    cfg = {"BASE_DATA_URL": "http://h:1/render-ws/v1", "RENDER_OWNER": "fibsem", "RENDER_PROJECT": "p"}
    assert renderws.all_z_values(cfg, "s") == [1.0, 2.0]
    assert seen == ["http://h:1/render-ws/v1/owner/fibsem/project/p/stack/s/zValues"]

