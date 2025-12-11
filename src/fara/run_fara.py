import asyncio
import argparse
import os
from .fara_agent import FaraAgent
from .browser.browser_bb import BrowserBB
import logging
from typing import Dict
from pathlib import Path
import json


# Configure logging to only show logs from fara.fara_agent
logging.basicConfig(
    level=logging.CRITICAL,
    format="%(message)s",
)

# Enable INFO level only for fara.fara_agent
fara_agent_logger = logging.getLogger("fara.fara_agent")
fara_agent_logger.setLevel(logging.INFO)

# Add a handler to ensure fara_agent logs are shown
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter("%(message)s"))
fara_agent_logger.addHandler(handler)
fara_agent_logger.propagate = False  # Don't propagate to root logger

logger = logging.getLogger(__name__)


DEFAULT_ENDPOINT_CONFIG = {
    "model": "microsoft/Fara-7B",
    "base_url": "http://localhost:5000/v1",
    "api_key": "not-needed",
}


async def run_fara_agent(
    initial_task: str = None,
    endpoint_config: Dict[str, str] = None,
    start_page: str = "https://www.bing.com/",
    headless: bool = True,
    downloads_folder: str = None,
    save_screenshots: bool = True,
    max_rounds: int = 100,
    use_browser_base: bool = False,
    enable_streaming: bool = False,
):
    # Initialize browser manager
    print("Initializing Browser...")
    browser_manager = BrowserBB(
        headless=headless,
        viewport_height=900,
        viewport_width=1440,
        page_script_path=None,
        browser_channel="firefox",
        browser_data_dir=None,
        downloads_folder=downloads_folder,
        to_resize_viewport=True,
        single_tab_mode=True,
        animate_actions=False,
        use_browser_base=use_browser_base,
        logger=logger,
    )
    print("Browser Running... Starting Fara Agent...")

    agent = FaraAgent(
        browser_manager=browser_manager,
        client_config=endpoint_config,
        start_page=start_page,
        downloads_folder=downloads_folder,
        save_screenshots=save_screenshots,
        max_rounds=max_rounds,
        enable_streaming=enable_streaming,
    )

    try:
        await agent.initialize()

        # Interactive loop
        task = initial_task
        first_round = True

        while True:
            if task is None:
                if first_round:
                    task = input("Enter task: ").strip()
                else:
                    task = input(
                        "\nEnter another task (or press Enter to exit): "
                    ).strip()

                if not task:
                    print("Exiting...")
                    break

            print("##########################################")
            print(f"Task: {task}")
            print("##########################################")

            try:
                print("Running Fara...\n")
                final_answer, all_actions, all_observations = await agent.run(task)
                print(f"\nFinal Answer: {final_answer}")
            except Exception as e:
                print(f"Error occurred: {e}")
            task = None
            first_round = False

    finally:
        # Close the agent and browser
        await agent.close()


def main():
    """CLI entry point for fara command."""
    parser = argparse.ArgumentParser(description="Run FARA agent interactively")
    parser.add_argument(
        "--task",
        type=str,
        required=False,
        help="Initial task for the FARA agent (optional)",
    )
    parser.add_argument(
        "--start_page",
        type=str,
        default="https://www.bing.com/",
        help="The starting page",
    )
    parser.add_argument(
        "--headful",
        action="store_true",
        help="Run the browser in headful mode (show GUI, default is headless)",
    )
    parser.add_argument(
        "--downloads_folder",
        type=str,
        default=None,
        help="Folder to save screenshots and downloads",
    )
    parser.add_argument(
        "--save_screenshots",
        action="store_true",
        help="Whether to save screenshots during the agent's operation",
    )
    parser.add_argument(
        "--max_rounds",
        type=int,
        default=100,
        help="Maximum number of rounds for the agent to run",
    )
    parser.add_argument(
        "--enable_streaming",
        action="store_true",
        help="Enable streaming output for generated text",
    )
    parser.add_argument(
        "--browserbase",
        action="store_true",
        help="Whether to use BrowserBase for browser management",
    )
    parser.add_argument(
        "--endpoint_config",
        type=Path,
        default="endpoint_configs/sglang_config.json",
        help="Path to the endpoint configuration JSON file. By default, tries local vllm on 5000 port",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key for the model endpoint (overrides endpoint_config)",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="Base URL for the model endpoint (overrides endpoint_config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (overrides endpoint_config)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides endpoint_config, default: 0.0 for Fara)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling parameter (overrides endpoint_config)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling parameter (overrides endpoint_config)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate (overrides endpoint_config)",
    )
    # SGLang-specific parameters
    parser.add_argument(
        "--min_p",
        type=float,
        default=None,
        help="Min-p sampling parameter (overrides endpoint_config)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Repetition penalty (overrides endpoint_config)",
    )
    parser.add_argument(
        "--enable_soft_thinking",
        action="store_true",
        default=None,
        help="Enable soft thinking mode (overrides endpoint_config)",
    )
    parser.add_argument(
        "--no_soft_thinking",
        action="store_true",
        help="Disable soft thinking mode (overrides endpoint_config)",
    )
    parser.add_argument(
        "--think_end_str",
        type=str,
        default=None,
        help="String that marks the end of thinking (overrides endpoint_config)",
    )
    parser.add_argument(
        "--early_stopping_entropy_threshold",
        type=float,
        default=None,
        help="Early stopping entropy threshold (overrides endpoint_config)",
    )
    parser.add_argument(
        "--early_stopping_length_threshold",
        type=int,
        default=None,
        help="Early stopping length threshold (overrides endpoint_config)",
    )
    parser.add_argument(
        "--after_thinking_temperature",
        type=float,
        default=None,
        help="Temperature after thinking phase (overrides endpoint_config)",
    )
    parser.add_argument(
        "--after_thinking_top_p",
        type=float,
        default=None,
        help="Top-p after thinking phase (overrides endpoint_config)",
    )
    parser.add_argument(
        "--after_thinking_top_k",
        type=int,
        default=None,
        help="Top-k after thinking phase (overrides endpoint_config)",
    )
    parser.add_argument(
        "--after_thinking_min_p",
        type=float,
        default=None,
        help="Min-p after thinking phase (overrides endpoint_config)",
    )
    parser.add_argument(
        "--gumbel_softmax_temperature",
        type=float,
        default=None,
        help="Gumbel softmax temperature (overrides endpoint_config)",
    )
    parser.add_argument(
        "--dirichlet_alpha",
        type=float,
        default=None,
        help="Dirichlet alpha parameter (overrides endpoint_config)",
    )

    args = parser.parse_args()

    if args.browserbase:
        assert os.environ.get(
            "BROWSERBASE_API_KEY"
        ), "BROWSERBASE_API_KEY environment variable must be set to use browserbase"
        assert os.environ.get(
            "BROWSERBASE_PROJECT_ID"
        ), "BROWSERBASE_API_KEY and BROWSERBASE_PROJECT_ID environment variables must be set to use browserbase"

    endpoint_config = DEFAULT_ENDPOINT_CONFIG
    if args.endpoint_config:
        with open(args.endpoint_config, "r") as f:
            endpoint_config = json.load(f)
            assert (
                "api_key" in endpoint_config
                and "base_url" in endpoint_config
                and "model" in endpoint_config
            ), "endpoint_config file must contain api_key, base_url, and model fields"
    # Override with command-line arguments if provided
    if args.api_key:
        endpoint_config["api_key"] = args.api_key
    if args.base_url:
        endpoint_config["base_url"] = args.base_url
    if args.model:
        endpoint_config["model"] = args.model
    if args.temperature is not None:
        endpoint_config["temperature"] = args.temperature
    if args.top_p is not None:
        endpoint_config["top_p"] = args.top_p
    if args.top_k is not None:
        endpoint_config["top_k"] = args.top_k
    if args.max_tokens is not None:
        endpoint_config["max_tokens"] = args.max_tokens
    # SGLang-specific parameter overrides
    if args.min_p is not None:
        endpoint_config["min_p"] = args.min_p
    if args.repetition_penalty is not None:
        endpoint_config["repetition_penalty"] = args.repetition_penalty
    if args.enable_soft_thinking:
        endpoint_config["enable_soft_thinking"] = True
    if args.no_soft_thinking:
        endpoint_config["enable_soft_thinking"] = False
    if args.think_end_str is not None:
        endpoint_config["think_end_str"] = args.think_end_str
    if args.early_stopping_entropy_threshold is not None:
        endpoint_config["early_stopping_entropy_threshold"] = args.early_stopping_entropy_threshold
    if args.early_stopping_length_threshold is not None:
        endpoint_config["early_stopping_length_threshold"] = args.early_stopping_length_threshold
    if args.after_thinking_temperature is not None:
        endpoint_config["after_thinking_temperature"] = args.after_thinking_temperature
    if args.after_thinking_top_p is not None:
        endpoint_config["after_thinking_top_p"] = args.after_thinking_top_p
    if args.after_thinking_top_k is not None:
        endpoint_config["after_thinking_top_k"] = args.after_thinking_top_k
    if args.after_thinking_min_p is not None:
        endpoint_config["after_thinking_min_p"] = args.after_thinking_min_p
    if args.gumbel_softmax_temperature is not None:
        endpoint_config["gumbel_softmax_temperature"] = args.gumbel_softmax_temperature
    if args.dirichlet_alpha is not None:
        endpoint_config["dirichlet_alpha"] = args.dirichlet_alpha

    asyncio.run(
        run_fara_agent(
            initial_task=args.task,
            endpoint_config=endpoint_config,
            start_page=args.start_page,
            headless=not args.headful,
            downloads_folder=args.downloads_folder,
            save_screenshots=args.save_screenshots,
            max_rounds=args.max_rounds,
            use_browser_base=args.browserbase,
            enable_streaming=args.enable_streaming,
        )
    )


if __name__ == "__main__":
    main()
