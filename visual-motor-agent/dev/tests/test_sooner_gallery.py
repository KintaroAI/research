from sooner_gallery import STUDIES,render


def test_offline_index(tmp_path):
    render(tmp_path)
    text = (tmp_path/"router-v1.html").read_text()
    assert len(STUDIES)==43 and STUDIES[351-320]=="Six worlds in one life"
    assert "__TITLES__" not in text and "https:" not in text
    assert "videos/forecast.mp4" in text and "images/accuracy.png" in text
