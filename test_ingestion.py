import sqlite3
from main import build_app

 
def main():
    # 1. Test Ingestion Service
    services = build_app()
    ingestion = services["ingestion"]

    target_sources = [
        "/home/chris/Desktop/agent_workspace/2604.25166v2.pdf",
        "/home/chris/Desktop/agent_workspace/Beginner's step-by-step guide to using Git.txt",
        "/home/chris/Desktop/agent_workspace/Regression evaluation metrics.md",
    ]
    for source in target_sources:
        count = ingestion.ingest_file(source)
        print(f"Ingested {count} new chunks.")

if __name__ == "__main__":
    main()