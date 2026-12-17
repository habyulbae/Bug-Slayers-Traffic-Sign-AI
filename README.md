# Bug Slayers — Traffic Sign AI

Streamlit app for the three trained GTSRB classifiers supplied with the project.

## Files
- `app.py`: Streamlit interface and navigation
- `model_utils.py`: model architectures, checkpoint loading, preprocessing, predictions
- `gtsrb_class_mapping.json`: class ID-to-name mapping (43 classes)
- `models/`: the three trained `.pth` checkpoints
- `style.css`: warm cream, lavender, blue and pink styling

## Run
Open this folder in VS Code, then run in the terminal:

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

The app uses the notebook's evaluation preprocessing: resize to 128×128, convert to tensor, then normalize with ImageNet mean and standard deviation. Model architectures match the supplied notebook. Pretrained weights are not downloaded at app runtime; the supplied trained checkpoints are loaded directly.

The displayed confidence is a softmax probability, not a guarantee of correctness.
