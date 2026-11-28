# Dog Spotter

A tiny web app that identifies dog breeds from your phone camera. 
It runs on your device. Based on TensorFlow.js and MobileNet.

## To test it locally

From a Mac device. Camera access needs a secure context, and `localhost` counts:

    cd dog-breed-app
    python3 -m http.server 8000

Then open http://localhost:8000 in Safari or Chrome.

## Notes

- The model knows ~117 breeds from the ImageNet dataset. Mixed breeds get the closest match.
- The app first checks that the picture looks like a dog at all, then ranks only the dog breeds.
- To improve accuracy later swap in a model fine-tuned on a dog-specific dataset (for example Stanford Dogs); the code in `app.js` is the only place that would change.
