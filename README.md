# Squat Form Checker

A real-time squat form checker. It watches you through a webcam, measures your joint angles, and colors the skeleton drawn over your body green for good form or red for bad form.

![Pose tracking during two squats](demo.gif)

*Early test of the pose tracking. The finished version colors the skeleton green or red.*

I built this in spring 2025 as my final project for a high school computer science class.

## How it works

1. **Find the body.** [MediaPipe](https://github.com/google-ai-edge/mediapipe) locates body landmarks (shoulders, hips, knees, ankles, and so on) in each frame.
2. **Measure the angles.** The code uses vectors between landmarks to calculate the angle at each joint.
3. **Classify the form.** A small PyTorch neural network takes the hip, knee, and ankle angles from both sides of the body and predicts good or bad form.
4. **Show the result.** OpenCV draws the skeleton on the video in green (good), red (bad), or white (standing upright).

## The dataset

I built the dataset myself from YouTube squat videos. I cut the videos into short clips, stepped through them frame by frame, and labeled each frame as good or bad form. The result is `Dataset/squatData.csv`: 126 labeled frames (82 good, 44 bad) from six clips.

The videos aren't included in this repo. The links are in `Dataset/links.txt`, and `Dataset/getVideos.py` downloads and cuts them.

## Run it

You need a webcam and Python 3.9 to 3.12.

```bash
pip install -r requirements.txt
python RealTimeAnalyzer/Analyzer.py
```

Stand so the camera can see your whole body. Press `Ctrl+C` in the terminal to stop.

To retrain the model on the included dataset:

```bash
python PytorchML/BuildNN.py
```

To add your own data, run `Dataset/getVideos.py`, then `Dataset/buildData.py` to label the frames. New labels are added to the end of `squatData.csv`.

## Limitations

This is a proof of concept.

- **Small dataset.** The model got 12 of 13 test frames right, but those frames came from the same clips it trained on. Expect it to do worse on new people and camera angles.
- **Good or bad only.** It doesn't say what is wrong, such as depth or knee position.
- **Speed.** The live view runs a little slowly.

With more time, I'd collect more examples of bad form, test on videos the model has never seen, and give specific feedback.

## Project layout

| Folder | What's in it |
|---|---|
| `RealTimeAnalyzer/` | The live webcam checker |
| `PytorchML/` | The neural network, training script, and trained model |
| `Dataset/` | The labeled data and the scripts that built it |
| `CV-Mediapipe-Testing/` | Early pose detection experiments |

## Credits

The neural network code is adapted from a PyTorch tutorial by Codemy. Released under the MIT License.
