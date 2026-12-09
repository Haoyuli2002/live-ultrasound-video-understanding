"""General-video training entry point for the shared Event Retrieval architecture."""
from event_retrieval.train import main as train


def main():
    train(general_video=True)

if __name__ == "__main__":
    main()
