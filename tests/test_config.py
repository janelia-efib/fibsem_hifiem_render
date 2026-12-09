import pytest
from hifiem_render.config import read_volume_config


def test_reads_values(tmp_path):
    (tmp_path / "00_config.sh").write_text(
        'export LAB_OR_PROJECT_GROUP="vps-efib"\n'
        'export BILL_TO="${LAB_OR_PROJECT_GROUP//-/}"\n'
        'SERVICE_HOST="10.0.0.1:8080"\nRENDER_OWNER="o"\nRENDER_PROJECT="p"\n'
        'RENDER_NRS_ROOT="/nrs/x"\nN5_PATH="/nrs/x/x.n5"\necho noise\n')
    cfg = read_volume_config(str(tmp_path))
    assert cfg["BILL_TO"] == "vpsefib"
    assert cfg["BASE_DATA_URL"] == "http://renderer.int.janelia.org:8080/render-ws/v1"
    assert cfg["WRITE_BASE_DATA_URL"] == "http://10.0.0.1:8080/render-ws/v1"
    assert cfg["N5_PATH"] == "/nrs/x/x.n5"


def test_missing_key_raises(tmp_path):
    (tmp_path / "00_config.sh").write_text('SERVICE_HOST="h:1"\n')
    with pytest.raises(ValueError, match="BILL_TO"):
        read_volume_config(str(tmp_path))
