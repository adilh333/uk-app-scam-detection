from appfraud.data.download import download_paysim


def test_download_exits_when_there_are_no_credentials(monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    assert download_paysim() == 2
