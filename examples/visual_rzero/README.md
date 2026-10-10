# Explore the R-Zero Style training on Think-with-Image style visual reasoning

## Main Components

- `Challenger`: Given an input image and a few regional proposals, a vlm generates a multiple choice question and answer to incentivize the model to reason about the image.
- `Solver`: A vlm that solves the question and provides the answer.
    - Can answer directly or use tools to answer.