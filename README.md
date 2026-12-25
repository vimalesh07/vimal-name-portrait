# A portrait written in my name

A black and white portrait made only of the name **Vimal**, written in 33 languages.
Python lays thousands of tiny words along the curves of the face, hair and shirt, then
animates them falling into place like snow while the code types itself below.

![Demo portrait of a made-up person](docs/demo.png)

*The picture above is a made-up demo person drawn by `make_demo.py`. My own photo is not in this repo.*

## Run it

```
pip install -r requirements.txt
python vimal_reel.py --still      # vimal_portrait.png, 5400 x 5950
python vimal_reel.py              # vimal_reel.mp4, 1080 x 1920, 30 fps, 48 s
```

## Use your own photo

Put two files of the same size in `assets/`. Git ignores both, so they stay on your computer.

- `person.png`: your photo with a transparent background
- `face_mask.png`: white where the face is, black everywhere else

The framing is set for a 1448 x 1086 picture with one eye near (990, 393). For another photo,
change `self.place`, `M` and `self.eye` in the `Portrait` class. Change `NAMES` to use your own name.

## How it works

1. **Flow:** edges and folds in the photo decide which way the words run.
2. **Packing:** words are laid end to end along that flow without overlapping, smaller where there is detail.
3. **Tone:** each word takes its brightness from the photo behind it.
4. **Animation:** the eye is written first, then face, hair and shirt, as the camera pulls back.

HarfBuzz shapes every script properly, including joined letters, vowel signs and right-to-left text.

## Fonts

Noto fonts and JetBrains Mono, under the SIL Open Font License 1.1 (`assets/fonts/OFL.txt`).
Copyright belongs to their authors, as recorded inside each font file.
