# Third-party notices

## YAMNet / TensorFlow Lite

This project downloads the YAMNet classification TensorFlow Lite model from TensorFlow Hub at build time:
https://tfhub.dev/google/lite-model/yamnet/classification/tflite/1

YAMNet is a Google/TensorFlow audio event classifier trained on AudioSet. The model is distributed under the Apache License 2.0 as indicated by its model listing. The AudioSet class map is obtained from the TensorFlow Models repository:
https://github.com/tensorflow/models/tree/master/research/audioset/yamnet

TensorFlow Lite runtime dependency: org.tensorflow:tensorflow-lite.
