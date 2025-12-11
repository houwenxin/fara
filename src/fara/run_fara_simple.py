"""
Simple Fara Client - Direct endpoint request without browser environment interaction.

This module provides a simplified way to call the Fara model endpoint directly
with an image and task, without setting up the full browser automation environment.
"""

import asyncio
import argparse
import base64
import io
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from PIL import Image
from openai import AsyncOpenAI

from ._prompts import get_computer_use_system_prompt
from .fara_types import (
    LLMMessage,
    SystemMessage,
    UserMessage,
    AssistantMessage,
    ImageObj,
    ModelResponse,
    message_to_openai_format,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_ENDPOINT_CONFIG = {
    "model": "microsoft/Fara-7B",
    "base_url": "http://localhost:5000/v1",
    "api_key": "not-needed",
}

DEFAULT_START_PAGE = "https://www.bing.com/"
DEFAULT_VIEWPORT_WIDTH = 1440
DEFAULT_VIEWPORT_HEIGHT = 900

MLM_PROCESSOR_IM_CFG = {
    "min_pixels": 3136,
    "max_pixels": 12845056,
    "patch_size": 14,
    "merge_size": 2,
}


class FaraSimpleClient:
    """
    A simple client to call Fara model endpoint directly.
    
    This client handles image preprocessing and API calls without any browser
    environment or action execution. It's useful for:
    - Testing the model endpoint
    - Getting model predictions without executing actions
    - Integration with custom environments
    """
    
    def __init__(
        self,
        client_config: Dict[str, Any],
        fn_call_template: str = "default",
        include_input_text_key_args: bool = True,
        enable_streaming: bool = False,
    ):
        """
        Initialize the simple Fara client.
        
        Args:
            client_config: Configuration for the OpenAI-compatible endpoint.
                Required keys: api_key, base_url, model
                Optional keys: temperature, top_p, top_k, max_tokens, etc.
            fn_call_template: Template for function call formatting.
            include_input_text_key_args: Whether to include input text key args.
            enable_streaming: Whether to enable streaming output.
        """
        self.client_config = client_config
        self.fn_call_template = fn_call_template
        self.include_input_text_key_args = include_input_text_key_args
        self.enable_streaming = enable_streaming
        
        self._openai_client = AsyncOpenAI(
            api_key=client_config.get("api_key"),
            base_url=client_config.get("base_url"),
        )
    
    def _preprocess_image(
        self, 
        image: Image.Image
    ) -> Tuple[Image.Image, int, int]:
        """
        Preprocess the image for the model.
        
        Returns:
            Tuple of (scaled_image, width, height)
        """
        system_info = get_computer_use_system_prompt(
            image,
            MLM_PROCESSOR_IM_CFG,
            include_input_text_key_args=self.include_input_text_key_args,
            fn_call_template=self.fn_call_template,
        )
        mlm_width, mlm_height = system_info["im_size"]
        scaled_image = image.resize((mlm_width, mlm_height))
        return scaled_image, mlm_width, mlm_height
    
    def _get_system_messages(
        self, 
        image: Image.Image
    ) -> Tuple[List[SystemMessage], Image.Image, int, int]:
        """
        Get system messages for the model call.
        
        Returns:
            Tuple of (system_messages, scaled_image, width, height)
        """
        system_info = get_computer_use_system_prompt(
            image,
            MLM_PROCESSOR_IM_CFG,
            include_input_text_key_args=self.include_input_text_key_args,
            fn_call_template=self.fn_call_template,
        )
        
        mlm_width, mlm_height = system_info["im_size"]
        scaled_image = image.resize((mlm_width, mlm_height))
        
        system_messages = []
        for msg in system_info["conversation"]:
            tmp_content = ""
            for content in msg["content"]:
                tmp_content += content["text"]
            system_messages.append(SystemMessage(content=tmp_content))
        
        return system_messages, scaled_image, mlm_width, mlm_height
    
    def _build_user_message(
        self, 
        task: str, 
        image: Image.Image,
    ) -> UserMessage:
        """Build a user message with image and task (matching fara_agent format)."""
        image_obj = ImageObj.from_pil(image)
        # Format: [ImageObj, task] - same as fara_agent.py
        content = [image_obj, task]
        return UserMessage(content=content, is_original=True)
    
    async def _make_model_call(
        self,
        history: List[LLMMessage],
        stream: bool = False,
    ) -> ModelResponse:
        """Make a model call using OpenAI client."""
        openai_messages = [message_to_openai_format(msg) for msg in history]
        request_params = {
            "model": self.client_config.get("model", "gpt-4o"),
            "messages": openai_messages,
            "stream": stream,
        }
        
        # Standard OpenAI parameters
        standard_params = [
            "temperature", "top_p", "max_tokens", 
            "frequency_penalty", "presence_penalty", "n",
        ]
        
        # SGLang/vLLM-specific parameters that need to go in extra_body
        extended_params = [
            "top_k", "min_p", "repetition_penalty",
            "after_thinking_temperature", "after_thinking_top_p", 
            "after_thinking_top_k", "after_thinking_min_p",
            "gumbel_softmax_temperature", "dirichlet_alpha",
            "think_end_str", "early_stopping_entropy_threshold", 
            "early_stopping_length_threshold", "enable_soft_thinking"
        ]
        
        extra_body = {}
        
        # Add standard parameters directly
        for param in standard_params:
            if param in self.client_config:
                request_params[param] = self.client_config[param]
        
        # Add extended parameters to extra_body
        for param in extended_params:
            if param in self.client_config:
                extra_body[param] = self.client_config[param]
        
        # If there are extended parameters, add them to request_params
        if extra_body:
            request_params["extra_body"] = extra_body

        # Print request JSON (excluding image data for readability)
        request_params_for_print = request_params.copy()
        if "messages" in request_params_for_print:
            messages_copy = []
            for msg in request_params_for_print["messages"]:
                msg_copy = msg.copy()
                if isinstance(msg_copy.get("content"), list):
                    content_copy = []
                    for item in msg_copy["content"]:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            content_copy.append({"type": "image_url", "image_url": {"url": "<base64 image data truncated>"}})
                        else:
                            content_copy.append(item)
                    msg_copy["content"] = content_copy
                messages_copy.append(msg_copy)
            request_params_for_print["messages"] = messages_copy
        print(f"\n{'='*50}\nREQUEST JSON:\n{'='*50}")
        print(json.dumps(request_params_for_print, indent=2, ensure_ascii=False))

        if stream:
            # Handle streaming response
            full_content = ""
            usage = {}
            stream_response = await self._openai_client.chat.completions.create(
                **request_params
            )
            async for chunk in stream_response:
                if chunk.choices and chunk.choices[0].delta.content:
                    content_chunk = chunk.choices[0].delta.content
                    full_content += content_chunk
                    print(content_chunk, end="", flush=True)
                if chunk.usage:
                    usage = {
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                        "total_tokens": chunk.usage.total_tokens,
                    }
            print()  # Print newline after streaming completes
            return ModelResponse(content=full_content, usage=usage, raw_json=None)
        else:
            # Handle non-streaming response
            response = await self._openai_client.chat.completions.create(
                **request_params
            )
            content = response.choices[0].message.content
            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            # Capture raw JSON response
            raw_json = response.model_dump()
            return ModelResponse(content=content, usage=usage, raw_json=raw_json)
    
    def parse_response(self, response_text: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse the model response to extract thoughts and action.
        
        Args:
            response_text: The raw response text from the model.
            
        Returns:
            Tuple of (thoughts, action_dict)
        """
        try:
            tmp = response_text.split("<tool_call>\n")
            thoughts = tmp[0].strip()
            action_text = tmp[1].split("\n</tool_call>")[0]
            try:
                action = json.loads(action_text)
            except json.decoder.JSONDecodeError:
                import ast
                action = ast.literal_eval(action_text)
            return thoughts, action
        except Exception as e:
            logger.error(f"Error parsing response: {response_text}", exc_info=True)
            raise e
    
    async def get_action(
        self,
        task: str,
        screenshot: Optional[Image.Image] = None,
        chat_history: Optional[List[LLMMessage]] = None,
        current_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get the next action from the model given a task and optional screenshot.
        
        Args:
            task: The task description.
            screenshot: The current screenshot as a PIL Image (optional for text-only).
            chat_history: Optional existing chat history to continue from.
            current_url: Current page URL (used for subsequent rounds).
            
        Returns:
            Dictionary containing:
                - thoughts: The model's reasoning
                - action: The action dict with action type and parameters
                - raw_response: The raw model response
                - usage: Token usage information
                - chat_history: The updated chat history
        """
        width, height = None, None
        
        if screenshot is not None:
            # Get system messages and preprocess image
            system_messages, scaled_image, width, height = self._get_system_messages(screenshot)
            
            # Build message history
            if chat_history is None:
                # First turn: [SystemMessages, UserMessage([ImageObj, task])]
                # Same format as fara_agent.py
                history = list(system_messages)
                user_msg = self._build_user_message(task, scaled_image)
                history.append(user_msg)
            else:
                # Continuation: use provided history and add new screenshot
                # Format: [ImageObj, "Current URL: xxx\nHere is the next screenshot..."]
                history = list(chat_history)
                image_obj = ImageObj.from_pil(scaled_image)
                text_prompt = "Here is the next screenshot. Think about what to do next."
                if current_url:
                    # Trim URL if too long (same as fara_agent)
                    max_url_chars = 100
                    trimmed_url = current_url[:max_url_chars] + "..." if len(current_url) > max_url_chars else current_url
                    text_prompt = f"Current URL: {trimmed_url}\n" + text_prompt
                user_msg = UserMessage(content=[image_obj, text_prompt])
                history.append(user_msg)
        else:
            # Text-only mode: no screenshot
            if chat_history is None:
                history = [
                    SystemMessage(content="You are a helpful assistant."),
                    UserMessage(content=task, is_original=True),
                ]
            else:
                history = list(chat_history)
                history.append(UserMessage(content=task))
        
        # Make model call
        response = await self._make_model_call(history, stream=self.enable_streaming)
        
        # Try to parse response (may not have tool_call format in text-only mode)
        try:
            thoughts, action = self.parse_response(response.content)
        except Exception:
            # For text-only responses without tool_call format
            thoughts = response.content
            action = None
        
        # Update history with assistant response
        history.append(AssistantMessage(content=response.content))
        
        return {
            "thoughts": thoughts,
            "action": action,
            "raw_response": response.content,
            "raw_json": response.raw_json,
            "usage": response.usage,
            "chat_history": history,
            "image_size": (width, height) if width else None,
        }
    
    async def get_action_from_file(
        self,
        task: str,
        screenshot_path: Optional[str] = None,
        chat_history: Optional[List[LLMMessage]] = None,
        current_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get the next action from the model given a task and optional screenshot file path.
        
        Args:
            task: The task description.
            screenshot_path: Path to the screenshot image file (optional).
            chat_history: Optional existing chat history to continue from.
            current_url: Current page URL (used for subsequent rounds).
            
        Returns:
            Same as get_action()
        """
        screenshot = Image.open(screenshot_path) if screenshot_path else None
        return await self.get_action(task, screenshot, chat_history, current_url)
    
    async def get_action_from_base64(
        self,
        task: str,
        screenshot_base64: str,
        chat_history: Optional[List[LLMMessage]] = None,
        current_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get the next action from the model given a task and base64 encoded screenshot.
        
        Args:
            task: The task description.
            screenshot_base64: Base64 encoded screenshot image.
            chat_history: Optional existing chat history to continue from.
            current_url: Current page URL (used for subsequent rounds).
            
        Returns:
            Same as get_action()
        """
        image_data = base64.b64decode(screenshot_base64)
        screenshot = Image.open(io.BytesIO(image_data))
        return await self.get_action(task, screenshot, chat_history, current_url)


async def capture_screenshot_from_url(
    url: str = DEFAULT_START_PAGE,
    viewport_width: int = DEFAULT_VIEWPORT_WIDTH,
    viewport_height: int = DEFAULT_VIEWPORT_HEIGHT,
    headless: bool = True,
) -> Image.Image:
    """
    Capture a screenshot from a URL using Playwright.
    Same as fara_agent's initial screenshot capture.
    
    Args:
        url: The URL to navigate to and capture.
        viewport_width: Browser viewport width.
        viewport_height: Browser viewport height.
        headless: Whether to run browser in headless mode.
        
    Returns:
        PIL Image of the screenshot.
    """
    from playwright.async_api import async_playwright
    
    async with async_playwright() as p:
        browser = await p.firefox.launch(headless=headless)
        context = await browser.new_context(
            viewport={"width": viewport_width, "height": viewport_height}
        )
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded")
        # Wait a bit for page to fully render
        await asyncio.sleep(1)
        screenshot_bytes = await page.screenshot()
        await browser.close()
        
    return Image.open(io.BytesIO(screenshot_bytes))


async def run_simple_inference(
    task: str,
    endpoint_config: Dict[str, Any],
    screenshot_path: Optional[str] = None,
    start_page: Optional[str] = None,
    enable_streaming: bool = False,
    headless: bool = True,
) -> Dict[str, Any]:
    """
    Run a single inference call.
    
    Args:
        task: The task description.
        endpoint_config: Configuration for the model endpoint.
        screenshot_path: Path to the screenshot image file (optional).
        start_page: URL to capture screenshot from (if screenshot_path not provided).
        enable_streaming: Whether to enable streaming output.
        headless: Whether to run browser in headless mode when capturing screenshot.
        
    Returns:
        Dictionary with thoughts, action, raw_response, and usage.
    """
    client = FaraSimpleClient(
        client_config=endpoint_config,
        enable_streaming=enable_streaming,
    )
    
    # Get screenshot: from file, from URL, or None
    screenshot = None
    if screenshot_path:
        screenshot = Image.open(screenshot_path)
    elif start_page:
        print(f"Capturing screenshot from: {start_page}")
        screenshot = await capture_screenshot_from_url(start_page, headless=headless)
    
    return await client.get_action(task, screenshot)


def main():
    """CLI entry point for simple fara inference."""
    parser = argparse.ArgumentParser(
        description="Run simple FARA inference without browser environment"
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task description for the model",
    )
    parser.add_argument(
        "--screenshot",
        type=str,
        required=False,
        default=None,
        help="Path to the screenshot image file (optional)",
    )
    parser.add_argument(
        "--start_page",
        type=str,
        default=DEFAULT_START_PAGE,
        help=f"URL to capture screenshot from (default: {DEFAULT_START_PAGE} if no screenshot provided)",
    )
    parser.add_argument(
        "--headful",
        action="store_true",
        help="Run browser in headful mode when capturing screenshot",
    )
    parser.add_argument(
        "--endpoint_config",
        type=Path,
        default="endpoint_configs/sglang_config.json",
        help="Path to the endpoint configuration JSON file",
    )
    parser.add_argument(
        "--enable_streaming",
        action="store_true",
        help="Enable streaming output for generated text",
    )
    # Standard parameters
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
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling parameter",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling parameter",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate",
    )
    # SGLang-specific parameters
    parser.add_argument(
        "--min_p",
        type=float,
        default=None,
        help="Min-p sampling parameter",
    )
    parser.add_argument(
        "--enable_soft_thinking",
        action="store_true",
        default=None,
        help="Enable soft thinking mode",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Output the result to a JSON file",
    )
    
    args = parser.parse_args()
    
    # Load endpoint config
    endpoint_config = DEFAULT_ENDPOINT_CONFIG.copy()
    if args.endpoint_config and Path(args.endpoint_config).exists():
        with open(args.endpoint_config, "r") as f:
            endpoint_config = json.load(f)
    
    # Override with command-line arguments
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
    if args.min_p is not None:
        endpoint_config["min_p"] = args.min_p
    if args.enable_soft_thinking:
        endpoint_config["enable_soft_thinking"] = True
    
    # Determine start_page: use provided value, or default if no screenshot
    start_page = args.start_page
    if not args.screenshot and not start_page:
        # Default to bing.com like fara_agent
        start_page = DEFAULT_START_PAGE
    
    # Run inference
    result = asyncio.run(
        run_simple_inference(
            task=args.task,
            endpoint_config=endpoint_config,
            screenshot_path=args.screenshot,
            start_page=start_page if not args.screenshot else None,
            enable_streaming=args.enable_streaming,
            headless=not args.headful,
        )
    )
    
    # Print results
    print("\n" + "=" * 50)
    print("INFERENCE RESULT")
    print("=" * 50)
    print(f"\nThoughts:\n{result['thoughts']}")
    if result['action']:
        print(f"\nAction:\n{json.dumps(result['action'], indent=2, ensure_ascii=False)}")
    if result['image_size']:
        print(f"\nImage Size: {result['image_size']}")
    if result['usage']:
        print(f"\nToken Usage: {result['usage']}")
    
    print(f"\nRaw Response:\n{result['raw_response']}")
    
    if result.get('raw_json'):
        print(f"\nRaw JSON:\n{json.dumps(result['raw_json'], indent=2, ensure_ascii=False)}")
    
    # Save to JSON if requested
    if args.output_json:
        output = {
            "task": args.task,
            "thoughts": result["thoughts"],
            "action": result["action"],
            "raw_response": result["raw_response"],
            "raw_json": result.get("raw_json"),
            "usage": result["usage"],
            "image_size": result["image_size"],
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nResult saved to: {args.output_json}")


if __name__ == "__main__":
    main()
