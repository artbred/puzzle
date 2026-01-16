import cv2
import requests
import os
import base64
import json
import numpy as np
from dataclasses import dataclass
from typing import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed


from dotenv import load_dotenv
load_dotenv()


@dataclass
class DirectionResponse:
    direction: str  # "LEFT" or "RIGHT"

    @classmethod
    def openrouter_schema(cls) -> dict:
        """Generate OpenRouter-compatible JSON schema."""
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "direction_response",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["LEFT", "RIGHT"]}
                    },
                    "required": ["direction"],
                    "additionalProperties": False,
                },
            },
        }

    @classmethod
    def from_json(cls, json_str: str) -> "DirectionResponse":
        """Parse JSON string into DirectionResponse."""
        data = json.loads(json_str)
        return cls(direction=data["direction"].upper().strip())


class PuzzleSolver:
    def __init__(
        self,
        puzzle_bytes: bytes,
        image_bytes: bytes,
        vllm_model="google/gemini-3-flash-preview",
        debug=False,
    ):
        self.puzzle: np.ndarray = self._decode_image(puzzle_bytes, with_alpha=True)
        self.image: np.ndarray = self._decode_image(image_bytes)

        self.openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY")
        self.vllm_model: str = vllm_model

        self.debug: bool = debug

        # Cached computations (computed once, reused)
        self._cached_gap_position: tuple[int, int] | None = None
        self._cached_grayscale_bg: np.ndarray | None = None
        self._cached_colored_puzzle: np.ndarray | None = None
        self._cached_puzzle_alpha: np.ndarray | None = None

    def _decode_image(self, img_bytes: bytes, with_alpha: bool = False) -> np.ndarray:
        """Decode image from raw bytes."""
        flag = cv2.IMREAD_UNCHANGED if with_alpha else cv2.IMREAD_COLOR
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(img_array, flag)

    def _to_grayscale_3ch(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale but keep 3 channels for merging."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _color_puzzle(
        self, color_bgr: tuple[int, int, int] = (255, 0, 255)
    ) -> np.ndarray:
        """Color the puzzle piece with a solid color, preserving alpha."""
        result = self.puzzle.copy()
        if result.shape[2] == 4:
            alpha = result[:, :, 3]
            mask = alpha > 0
            result[mask, 0] = color_bgr[0]  # B
            result[mask, 1] = color_bgr[1]  # G
            result[mask, 2] = color_bgr[2]  # R
        return result

    def _get_gap_position(self) -> tuple[int, int]:
        """Get gap position (cached after first computation)."""
        if self._cached_gap_position is None:
            self._cached_gap_position = self._find_gap_position()
        return self._cached_gap_position

    def _get_cached_grayscale_bg(self) -> np.ndarray:
        """Get grayscale background (cached after first computation)."""
        if self._cached_grayscale_bg is None:
            self._cached_grayscale_bg = self._to_grayscale_3ch(self.image)
        return self._cached_grayscale_bg

    def _get_cached_colored_puzzle(self) -> tuple[np.ndarray, np.ndarray]:
        """Get colored puzzle and alpha mask (cached after first computation)."""
        if self._cached_colored_puzzle is None:
            self._cached_colored_puzzle = self._color_puzzle()
            self._cached_puzzle_alpha = self._cached_colored_puzzle[:, :, 3] / 255.0
        return self._cached_colored_puzzle, self._cached_puzzle_alpha

    def _find_gap_position(self) -> tuple[int, int]:
        """Find the gap position using edge-based template matching."""
        # Create edge template from puzzle alpha mask
        alpha = self.puzzle[:, :, 3]
        template_edges = cv2.Canny(alpha, 50, 150)

        # Get edges from original image
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        image_edges = cv2.Canny(gray, 50, 150)

        # Template match on edges
        result = cv2.matchTemplate(image_edges, template_edges, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)

        return max_loc  # (x, y)

    def merge_puzzle_with_image(
        self, move_x: int = 0, iteration: int = 0
    ) -> tuple[np.ndarray, int]:
        """Create single image with cyan gap and magenta puzzle overlay."""
        image_h, image_w = self.image.shape[:2]
        puzzle_h, puzzle_w = self.puzzle.shape[:2]

        x = move_x
        if move_x == -1:
            x = (image_w - puzzle_w) // 2

        y = (image_h - puzzle_h) // 2

        # Use cached grayscale background (copy since we modify)
        result = self._get_cached_grayscale_bg().copy()

        # Use cached gap position
        gap_x, gap_y = self._get_gap_position()
        alpha_mask = self.puzzle[:, :, 3] > 0
        for c, val in enumerate([255, 255, 0]):  # Cyan BGR
            result[gap_y : gap_y + puzzle_h, gap_x : gap_x + puzzle_w, c][
                alpha_mask
            ] = val

        # Use cached colored puzzle and alpha
        colored_puzzle, alpha = self._get_cached_colored_puzzle()
        puzzle_rgb = colored_puzzle[:, :, :3]
        for c in range(3):
            result[y : y + puzzle_h, x : x + puzzle_w, c] = (
                alpha * puzzle_rgb[:, :, c]
                + (1 - alpha) * result[y : y + puzzle_h, x : x + puzzle_w, c]
            )

        if self.debug:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            filename = f"{output_dir}/attempt_{iteration:02d}_x{x}.png"
            cv2.imwrite(filename, result)
            print(
                f"Debug: Saved attempt {iteration} (puzzle at x={x}, gap at x={gap_x}) to {filename}"
            )

        return result, x

    def _image_to_base64(
        self,
        image: np.ndarray,
        format: str = ".jpeg",
        max_dimension: int | None = 800,
        quality: int = 85,
    ) -> str:
        """Convert an image to base64 string with optional optimization.

        Args:
            image: Input image array
            format: Image format (.jpeg or .png)
            max_dimension: Resize if larger (None to disable)
            quality: JPEG quality (1-100)
        """
        img = image

        # Resize if needed for faster API transmission
        if max_dimension is not None:
            h, w = img.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Encode with quality setting
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality] if format == ".jpeg" else []
        _, buffer = cv2.imencode(format, img, encode_params)
        mime_type = "image/png" if format == ".png" else "image/jpeg"
        return f"data:{mime_type};base64," + base64.b64encode(buffer).decode("utf-8")

    def _openrouter_request(self, messages: list[dict]) -> DirectionResponse:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.openrouter_api_key}",
            },
            json={
                "model": self.vllm_model,
                "messages": messages,
                "temperature": 0,
                "response_format": DirectionResponse.openrouter_schema(),
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return DirectionResponse.from_json(content)

    def _get_direction_with_retry(
        self, current_x: int, image_base64: str, max_retries: int = 2
    ) -> str:
        """Get LEFT/RIGHT direction with retry on invalid responses."""
        attempts = 0
        while attempts <= max_retries:
            try:
                response = self._openrouter_request(
                    self._direction_prompt(current_x, image_base64)
                )
                direction = response.direction

                if direction in ("LEFT", "RIGHT"):
                    return direction

                # Unexpected value - retry
                attempts += 1
                print(
                    f"Unexpected response '{direction}', retrying ({attempts}/{max_retries + 1})"
                )

            except (json.JSONDecodeError, KeyError) as e:
                attempts += 1
                print(f"Parse error: {e}, retrying ({attempts}/{max_retries + 1})")

        raise RuntimeError(
            f"Failed to get valid direction after {max_retries + 1} attempts"
        )

    def _query_position(self, x: int, iteration: int) -> tuple[int, str]:
        """Query a single position and return (x, direction). Thread-safe."""
        merged_image, _ = self.merge_puzzle_with_image(move_x=x, iteration=iteration)
        image_base64 = self._image_to_base64(merged_image)
        direction = self._get_direction_with_retry(x, image_base64)
        return (x, direction)

    def _direction_prompt(self, current_x: int, image_base64: str) -> list[dict]:
        return [
            {
                "role": "system",
                "content": """You analyze a puzzle slider image.

The image shows:
- A CYAN puzzle-shaped region (the TARGET gap position)
- A MAGENTA puzzle piece (the CURRENT position)

Your task: Determine which direction the MAGENTA piece should move to cover the CYAN gap.

Rules:
- If CYAN is visible to the LEFT of MAGENTA → the piece must move LEFT
- If CYAN is visible to the RIGHT of MAGENTA → the piece must move RIGHT
- If CYAN is mostly/fully covered by MAGENTA → the puzzle is aligned

Respond with "LEFT" or "RIGHT" in JSON format.""",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"The MAGENTA puzzle piece is at X={current_x}. Which direction should it move to cover the CYAN gap?",
                    },
                    {"type": "image_url", "image_url": {"url": image_base64}},
                ],
            },
        ]

    def solve(
        self, threshold: int = 3, max_iterations: int = 20, overlap_ratio: float = 0.15
    ) -> int | None:
        """Solve the puzzle using binary search with overlapping regions for recovery."""
        image_w = self.image.shape[1]
        puzzle_w = self.puzzle.shape[1]

        left = 0
        right = image_w - puzzle_w
        last_mid = None

        for iteration in range(max_iterations):
            if (right - left) <= threshold:
                result = (left + right) // 2
                print(
                    f"Binary search converged at x={result} (bounds: [{left}, {right}])"
                )
                return result

            mid = (left + right) // 2

            # Detect if stuck at same position
            if mid == last_mid:
                overlap = 0
            else:
                overlap = int((right - left) * overlap_ratio)

            last_mid = mid

            # Single image with both cyan gap and magenta puzzle
            merged_image, _ = self.merge_puzzle_with_image(
                move_x=mid, iteration=iteration
            )
            image_base64 = self._image_to_base64(merged_image)

            direction = self._get_direction_with_retry(mid, image_base64)

            print(
                f"Iteration {iteration}: x={mid}, direction={direction}, bounds=[{left}, {right}], overlap={overlap}"
            )

            if direction == "LEFT":
                right = min(mid + overlap, right)
            else:  # RIGHT
                left = max(mid - overlap, left)

        result = (left + right) // 2
        print(f"Max iterations ({max_iterations}) reached, best guess: x={result}")
        return result

    def solve_parallel(
        self,
        threshold: int = 3,
        max_iterations: int = 15,
        partitions: int = 3,
        max_workers: int = 3,
        on_bounds_update: Callable[[int, int, int], None] | None = None,
    ) -> int | None:
        """Solve using N-ary search with parallel API queries.

        Args:
            threshold: Stop when search range <= threshold pixels
            max_iterations: Maximum search iterations
            partitions: Number of partitions (2=binary, 3=ternary, 4=quaternary)
            max_workers: Maximum concurrent API calls
            on_bounds_update: Optional callback(left, right, iteration) called after each iteration

        Returns:
            x-coordinate of solution, or None if failed
        """
        image_w = self.image.shape[1]
        puzzle_w = self.puzzle.shape[1]

        left = 0
        right = image_w - puzzle_w
        iteration_count = 0

        print(f"Starting {partitions}-ary parallel search (range: {right - left}px)")

        # Emit initial bounds
        if on_bounds_update:
            on_bounds_update(left, right, -1)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for iteration in range(max_iterations):
                search_range = right - left

                if search_range <= threshold:
                    result = (left + right) // 2
                    print(
                        f"Converged at x={result} after {iteration_count} API calls (bounds: [{left}, {right}])"
                    )
                    return result

                # Calculate query points (partitions - 1 points to query)
                step = search_range // partitions
                query_points = [left + step * (i + 1) for i in range(partitions - 1)]

                # Submit all queries in parallel
                futures = {
                    executor.submit(self._query_position, x, iteration * 10 + i): x
                    for i, x in enumerate(query_points)
                }

                # Collect results
                results = {}
                for future in as_completed(futures):
                    x, direction = future.result()
                    results[x] = direction
                    iteration_count += 1

                # Sort by position and find narrowest valid range
                sorted_points = sorted(results.keys())

                if self.debug:
                    directions_str = ", ".join(
                        f"x={x}:{results[x]}" for x in sorted_points
                    )
                    print(
                        f"Iter {iteration}: [{left}, {right}] -> queries: {directions_str}"
                    )

                # Find the range that contains the target
                # The target is where direction changes from RIGHT to LEFT
                new_left, new_right = left, right

                for x in sorted_points:
                    if results[x] == "RIGHT":
                        # Target is to the right of x
                        new_left = max(new_left, x)
                    else:  # LEFT
                        # Target is to the left of x
                        new_right = min(new_right, x)
                        break  # First LEFT means all further points are also LEFT

                left, right = new_left, new_right

                # Emit updated bounds after each iteration
                if on_bounds_update:
                    on_bounds_update(left, right, iteration)

        result = (left + right) // 2
        print(
            f"Max iterations reached, best guess: x={result} (total API calls: {iteration_count})"
        )
        return result


def main():
    """Test the puzzle solver execution."""
    import sys

    # Default test paths - can be overridden via command line
    puzzle_path = sys.argv[1] if len(sys.argv) > 1 else "puzzle.png"
    image_path = sys.argv[2] if len(sys.argv) > 2 else "image.png"

    print("Puzzle solver test")
    print(f"  Puzzle: {puzzle_path}")
    print(f"  Image:  {image_path}")
    print()

    try:
        with open(puzzle_path, 'rb') as f:
            puzzle_bytes = f.read()
        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        solver = PuzzleSolver(
            puzzle_bytes,
            image_bytes,
            debug=True
        )

        # Use parallel ternary search for best performance
        print("Starting parallel solve (ternary search)...")
        result = solver.solve_parallel(partitions=3, max_workers=3)

        if result is not None:
            print(f"\nSolution found: x={result}")
        else:
            print("\nFailed to find solution")

        return result

    except FileNotFoundError as e:
        print(f"Error: Could not load image - {e}")
        print("Usage: python main.py <puzzle.png> <image.png>")
        return None
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()