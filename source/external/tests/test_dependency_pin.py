from pathlib import Path

def test_python_client_pin_is_published_115_version():
    req=(Path(__file__).resolve().parents[1]/'requirements_external.txt').read_text()
    assert 'qdrant-client==1.15.1' in req.splitlines()
    assert 'qdrant-client>=1.15.5' not in req

def test_external_server_still_fixed_to_1155():
    src=(Path(__file__).resolve().parents[1]/'external'/'validate_external.py').read_text()
    assert "server_version=='1.15.5'" in src
