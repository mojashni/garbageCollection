# garbageCollection
garbage collection machine learning assignment

all aspects of the program except feature_extractor and the pre-trained models function by using extracted feature vectors and applies OFFLINE TRAINING and INFERENCE

The group has completed the assignment by tasking work on different modules of the system. Files have been created for: 
- pre-trained image model class: image_model.py
- pre-trained text_model class: text_model.py
- custom classification head class for training and prediction: classification_head.py
- pre-trained model feature vector extraction for final head input: feature_extractor.py
- post training prediction with test set: predict.py
- full end to end feature extraction, training, and prediciton: pipeline.py

At the end, the final model selected was applied to a simplified jupyter notebook file. 


## model description

Input models: 
- resnet50
- bert-base-uncased

custom model(s): 
- feature projection networks -> 2 independant single layer linear nueral nets that "project" output feature vectors to a new vector
- classification head -> input layer matching feature projection output -> hidden layers -> 4 outputs mapping to blue, green, black, other
    - linear -> relu -> dropout on all hidden layers. 









