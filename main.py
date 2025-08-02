import traceback
from loguru import logger

from training.model_trainer import ModelTrainer

# from dataset.alpaca import alpaca


def main():
    tool_training = ModelTrainer(
        model_folder_name="~/models/qwen38b",
        result_model_folder_name="~/models/qwen38b-ToolAlpaca-scaled",
        dataset_filename="dataset/alpaca.jsonl",
        batch_size=1,
    )

    tool_training.train()
    # alpaca()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        traceback.print_exc()
        exit(1)
