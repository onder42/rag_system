from pathlib import Path


class ResearchService:
    def __init__(self, engine, file_handler, base_dir: str = "data/research"):
        self.engine = engine
        self.file_handler = file_handler
        self.base_dir = Path(base_dir)

    def create_save_path(self, topic: str, search_type: str) -> Path:
        formatted_topic = topic.replace(" ", "_")
        formatted_search_type = search_type.replace(" ", "_")
        return self.base_dir / formatted_topic / f"{formatted_topic}_{formatted_search_type}.json"

    def search_wikipedia(self, topic: str):
        output_path = self.create_save_path(topic, "wikipedia")
        page_data = self.engine.fetch_wikipedia_data(topic)
        if page_data is not None:
            self.file_handler.save_json(page_data, output_path)
        return page_data

    def search_web(self, topic: str):
        output_path = self.create_save_path(topic, "web_search")
        search_data = self.engine.fetch_web_search(topic)
        if search_data is not None:
            self.file_handler.save_json(search_data, output_path)
        return search_data

    def search_youtube(self, topic: str, max_results: int = 10):
        output_path = self.create_save_path(topic, "youtube")
        youtube_data = self.engine.fetch_youtube_search(topic, max_results=max_results)
        if youtube_data is not None:
            self.file_handler.save_json(youtube_data, output_path)
        return youtube_data
