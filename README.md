# Solving Slider Puzzle CAPTCHAs with VLLMs + Binary Search

A Python tool that combines Vision Language Models (VLLMs) with binary search to automatically solve slider puzzle CAPTCHAs. The AI vision model guides the search by determining which direction the puzzle piece should move, enabling rapid convergence to the correct position.

## How It Works

1. **Input**: Takes two images:
   - A background image with a puzzle-shaped gap
   - A puzzle piece image (PNG with transparency)

2. **Gap Detection**: Uses edge-based template matching (Canny edge detection + OpenCV) to locate the target gap position in the background

3. **Visual Encoding**: Creates a grayscale visualization where:
   - **Cyan** highlights the target gap position
   - **Magenta** shows the current puzzle piece position

4. **AI-Guided Search**: Queries a Vision LLM (via OpenRouter API) to determine if the puzzle should move LEFT or RIGHT

5. **Convergence**: Uses binary or parallel N-ary search to quickly converge on the correct x-coordinate

## Input Examples

### Background Image
The background image contains a puzzle-shaped gap where the piece needs to be placed:

![Background](data/3ad123f666d63f360084edf042285a2a.jpg)

### Puzzle Piece
The puzzle piece with transparency (alpha channel):

![Puzzle Piece](data/3ad123f666d63f360084edf042285a2a.frag.png)

## Output Examples

### Search Iteration (Early)
Early in the search, the magenta piece is far from the cyan target:

![Early Attempt](output/attempt_00_x72.png)

### Search Iteration (Converged)
After convergence, the magenta piece covers the cyan gap:

![Converged](output/attempt_30_x146.png)

## Usage

```bash
python main.py <puzzle.png> <image.jpg>
```

### Example

```bash
python main.py data/3ad123f666d63f360084edf042285a2a.frag.png data/3ad123f666d63f360084edf042285a2a.jpg
```

## Configuration

Set your OpenRouter API key in a `.env` file:

```
OPENROUTER_API_KEY=your_api_key_here
```

## Dependencies

- OpenCV (`cv2`)
- NumPy
- Requests
- python-dotenv

## Algorithm Options

The solver supports two search strategies:

- **Binary Search** (`solve()`): Sequential queries, simpler approach
- **Parallel N-ary Search** (`solve_parallel()`): Concurrent queries for faster convergence

Default uses ternary search with 3 parallel workers.
