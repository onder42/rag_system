import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from src.domain.research.research_engine import ResearchEngine
from src.domain.research.research_service import ResearchService
from src.infrastructure.file_handler import FileHandler


def test_research_engine_init_env_resolution():
    with patch.dict("os.environ", {"SERPAPI_API_KEY": "env_serp_key", "YOUTUBE_API_KEY": "env_youtube_key"}):
        engine = ResearchEngine()
        assert engine.serp_api_key == "env_serp_key"
        assert engine.youtube_api_key == "env_youtube_key"


def test_research_engine_init_overrides():
    engine = ResearchEngine(serp_api_key="custom_serp", youtube_api_key="custom_youtube")
    assert engine.serp_api_key == "custom_serp"
    assert engine.youtube_api_key == "custom_youtube"


@patch("wikipediaapi.Wikipedia")
def test_fetch_wikipedia_data_success(mock_wikipedia_cls):
    mock_page = MagicMock()
    mock_page.exists.return_value = True
    mock_page.title = "Python"
    mock_page.fullurl = "https://en.wikipedia.org/wiki/Python"
    mock_page.summary = "Python summary"
    mock_page.text = "Python full text"

    mock_wiki_instance = MagicMock()
    mock_wiki_instance.page.return_value = mock_page
    mock_wikipedia_cls.return_value = mock_wiki_instance

    engine = ResearchEngine()
    data = engine.fetch_wikipedia_data("Python")
    assert data is not None
    assert data["title"] == "Python"
    assert data["summary"] == "Python summary"


@patch("wikipediaapi.Wikipedia")
def test_fetch_wikipedia_data_not_exists(mock_wikipedia_cls):
    mock_page = MagicMock()
    mock_page.exists.return_value = False

    mock_wiki_instance = MagicMock()
    mock_wiki_instance.page.return_value = mock_page
    mock_wikipedia_cls.return_value = mock_wiki_instance

    engine = ResearchEngine()
    data = engine.fetch_wikipedia_data("NonExistentTopic12345")
    assert data is None


@patch("requests.get")
def test_fetch_web_search_success(mock_requests_get):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"organic_results": [{"title": "Test Result"}]}
    mock_requests_get.return_value = mock_resp

    engine = ResearchEngine(serp_api_key="fake_serp_key")
    data = engine.fetch_web_search("quantum computing")
    assert data == {"organic_results": [{"title": "Test Result"}]}
    mock_requests_get.assert_called_once()


def test_fetch_web_search_missing_key():
    with patch("os.getenv", return_value=None):
        engine = ResearchEngine(serp_api_key=None)
        data = engine.fetch_web_search("quantum computing")
        assert data is None


@patch("src.domain.research.research_engine.build")
def test_fetch_youtube_search_success(mock_build):
    mock_youtube = MagicMock()
    mock_request = MagicMock()
    mock_request.execute.return_value = {"items": [{"id": {"videoId": "abc123xyz"}, "snippet": {"title": "Test Video"}}]}
    mock_youtube.search().list.return_value = mock_request
    mock_build.return_value = mock_youtube

    engine = ResearchEngine(youtube_api_key="fake_youtube_key")
    data = engine.fetch_youtube_search("python tutorial")
    assert data is not None
    assert "items" in data
    mock_build.assert_called_once_with("youtube", "v3", developerKey="fake_youtube_key")


def test_fetch_youtube_search_missing_key():
    with patch("os.getenv", return_value=None):
        engine = ResearchEngine(youtube_api_key=None)
        data = engine.fetch_youtube_search("python tutorial")
        assert data is None


@patch("src.infrastructure.file_handler.FileHandler")
@patch("src.domain.research.research_engine.ResearchEngine")
def test_research_service_saves_when_data_returned(mock_engine_cls, mock_file_handler_cls):
    mock_engine = mock_engine_cls.return_value
    mock_file_handler = mock_file_handler_cls.return_value

    mock_engine.fetch_wikipedia_data.return_value = {"title": "Test"}
    mock_engine.fetch_web_search.return_value = {"search": "results"}
    mock_engine.fetch_youtube_search.return_value = {"videos": []}

    service = ResearchService(engine=mock_engine, file_handler=mock_file_handler, base_dir="data/research")

    # Test wikipedia
    res_wiki = service.search_wikipedia("Python")
    assert res_wiki == {"title": "Test"}
    mock_file_handler.save_json.assert_called_once()

    # Test web
    mock_file_handler.reset_mock()
    res_web = service.search_web("Python")
    assert res_web == {"search": "results"}
    mock_file_handler.save_json.assert_called_once()

    # Test youtube
    mock_file_handler.reset_mock()
    res_yt = service.search_youtube("Python")
    assert res_yt == {"videos": []}
    mock_file_handler.save_json.assert_called_once()


@patch("src.infrastructure.file_handler.FileHandler")
@patch("src.domain.research.research_engine.ResearchEngine")
def test_research_service_does_not_save_when_data_is_none(mock_engine_cls, mock_file_handler_cls):
    mock_engine = mock_engine_cls.return_value
    mock_file_handler = mock_file_handler_cls.return_value

    mock_engine.fetch_wikipedia_data.return_value = None
    mock_engine.fetch_web_search.return_value = None
    mock_engine.fetch_youtube_search.return_value = None

    service = ResearchService(engine=mock_engine, file_handler=mock_file_handler, base_dir="data/research")

    # Test wikipedia returning None
    res_wiki = service.search_wikipedia("UnknownTopic")
    assert res_wiki is None
    mock_file_handler.save_json.assert_not_called()

    # Test web returning None
    res_web = service.search_web("UnknownQuery")
    assert res_web is None
    mock_file_handler.save_json.assert_not_called()

    # Test youtube returning None
    res_yt = service.search_youtube("UnknownQuery")
    assert res_yt is None
    mock_file_handler.save_json.assert_not_called()
