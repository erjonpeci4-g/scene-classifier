# Scene Classifier

A model that tells what kind of place a photo shows: buildings, forest, glacier, mountain, sea or street. Group project for the Deep Learning module of the MSc in AI and Data Science, by Erjon Peci, Jon Kutllovci and Senat Zeneli.

Try it in your browser: [erjon.me/scene-classifier](https://erjon.me/scene-classifier)

## Result

94% of 3,000 photos right (macro F1 0.941). The same 3,000 photos were used to choose the best training round, so expect a little less on new ones. Forest is the easiest (F1 0.996), glacier (0.890) and mountain (0.896) are the hardest because they often look alike.

## How it works

EfficientNet-B2, already trained on ImageNet, is retrained on about 14,000 photos in PyTorch. MixUp, CutMix, label smoothing and class weights keep it from memorising. At the end each photo is read 8 times in slightly different versions and the answers are averaged, which added only 0.0007.

## Run it

```
pip install -r requirements.txt
jupyter notebook scene_classifier.ipynb
```

The notebook expects the [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) photos and downloads them from Kaggle. A graphics card helps a lot. Training saves `outputs/best_model.pth`, which `predict.py` uses. The trained weights are not in this repository.
