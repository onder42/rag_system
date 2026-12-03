import sqlite3
from main import build_app

 
def main():
    services = build_app()

    # 4. Test Research Service
    search_term = "SQL"
    youtube_search = services["research"].search_youtube(search_term)
    web_search = services["research"].search_web(search_term)
    youtube_search = services["research"].search_wikipedia(search_term)
    print("Searches saved:")


if __name__ == "__main__":
    main()

