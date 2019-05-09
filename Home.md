# Mobile Activity Recognition - 

Action Recognition is a classification problem where the model is provided with a video clip as an input and the model classifies the video as a particular action. The task is one of the most challenging problems in Computer Vision as it requires processing the information in both domains i.e. spatial and temporal domain. This is also the main reason the task becomes highly computationally expensive. 

## Approaches to solving the problem - 

The problem can be approached using many computer vision technologies. The action recognition deals with the task of capturing the motion between multiple frames and then evaluating the result based on that. So many techniques have been used in the literature like calculating optical flow, pose estimates, and then feeding this data to a Recurrent Neural Network to analyze it in the temporal domain. 

- Single stream networks calculated the optical flow for merged the information from consecutive frames using 2D pre-trained convolution networks, the fusion was done in various ways, for example, Single frame, late fusion, early fusion, and slow fusion. 
- One of the approaches involved using the two-stream architecture where two parallel streams of CNN were used to process the information. The first stream was responsible for using the spatial information whereas the other stream used the precalculated optical flow as an input. The model was state of the art for UCF-101 dataset when launched. 

There have been many such approaches which focus on using the image features as an input along with the optical flow and process them using different deep learning architectures. These architectures have been discussed in this [blog](http://blog.qure.ai/notes/deep-learning-for-videos-action-recognition-review#t3d) by Qure.ai in brief - 

- Another approach to Action Recognition is more focussed towards Human Action Recognition and uses the pose information calculated from each frame to predict the action. The Pose Estimation is a deeply studied problem and there has been a good amount of research to perform the task in real time using less computational resources. Since our project deals with the training of the model for edge devices like Mobile devices we will start approaching the problem using the Pose Estimation for calculating spatial features. 

## Pose Estimation - 

What is Human Pose Estimation - 

Human Pose Estimation is the problem of marking the skeleton key points on the Human Image frame using deep learning. Human Pose Estimation can also be divided into two categories for the purpose of understanding the problem better - 
1. The problem can be studied as a Single person Pose estimation where we assume that there is a single person in the image frame. 
2. The second problem is Multi-Person Pose Estimation. There can be one or more than 1 person in the frame. 

### Single Person Pose Estimation - 

Single person pose estimation problem has been approached using many methods, some being non-deep learning approaches. The state of the art solution to the problem is a deep learning approach. To understand how this problem is solved there are two important papers which can be referred to - [DeepPose: Human Pose Estimation via Deep Neural Networks](https://arxiv.org/abs/1312.4659) and [Convolutional Pose Machines](https://arxiv.org/abs/1602.00134). 

DeepPose is a 2013 paper by Google Research. The paper approaches the problem of Pose Estimation as a regression problem and solves it using the cascaded approach. The loss function defined for the model is an L2 Norm Regression loss between the actual pose and the predicted pose. The simple single CNN pipeline is restricted by the dimension of the input image and cannot look at details. Also increasing the dimensions is not the solution as the number of parameters will increase drastically. 

So, this problem has been tacked using multiple regressors which calculate the displacement of joint from the previous location to joint location refining the Poses after each stage. Also, the images are cropped using the previous pose estimates and then fed to the network by normalizing poses according to the cropping. So, the current regression network will actually be able to focus on more detail. 

One of the major drawbacks of such a network is that it is not trained as a single network and requires special Post processing after each stage. 

Convolutional Pose Machines was the 2016 paper by CMU which tacked both the above problems and designed as a single Network with multiple stages where the training can happen at once and there is no special pose processing required. This network also defines the loss function by summing the l2 Regression loss for each stage to solve the problem of vanishing gradients. The input to each stage is the image features along with the predictions from the previous stage. Following is the representation of the model architecture from the [Convolutional Pose Machines Paper](https://arxiv.org/abs/1602.00134). 

Link for collection of all 2D Pose Estimation papers - [GitHub - cbsudux/awesome-human-pose-estimation: A collection of awesome resources in Human Pose estimation.](https://github.com/cbsudux/awesome-human-pose-estimation)

### Multi-Person Pose Estimation - 

Multi-person pose estimation also works in a similar way. It calculates the coordinates of all the key points in a given frame. But how do we calculate which key points belong to the same person? This problem is approached addressed by the following paper using part affinity fields and using Graph theory i.e. Bi-partite graph matching to connect the key points. ([Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields](https://arxiv.org/abs/1611.08050))

The state of the art model for Pose Estimation is published by the CMU : [OpenPose: Real-time Multi-Person 2D Pose Estimation using Part Affinity Fields](https://arxiv.org/abs/1812.08008)

## Action Recognition - 

Pose estimation is the problem where we consider individual frames as input and train the network to calculate Human Pose key points for each frame. So for the classification problem, we require a network which can process the temporal information well. So the key points extracted has been fed to the LSTM network which is responsible for classifying the action. 

For skeleton based action recognition there have been multiple approaches i.e. one interesting approach is using Hierarchical LSTM network which involves using merging limbs in a Hierarchial fashion which helps the model understand the action better from poses. 

Following article is a compilation of all such papers : [GitHub - XiaoCode-er/Skeleton-Based-Action-Recognition-Papers: The paper list about skeleton-based action recognition.](https://github.com/XiaoCode-er/Skeleton-Based-Action-Recognition-Papers)

## Implementation - 

For starting with the project we have planned to work on Single Person Pose Estimation, for naive implementation we have ignored all the corner case scenarios i.e. occlusions, noisy videos, multi-person videos, and used the datasets which have been created in a controlled environment. 

The implementation has been done in two parts - 

### 1. Pose Estimation - 

For the task of Pose Estmation, we have considered the [this](https://github.com/edvardHua/PoseEstimationForMobile) implementation by edvardHua for Convolutional Pose Machines, this implementation has been done by considering the edge device computations in mind. This model has been trained on the AI Challenger dataset(link provided by the original author in the GitHub Repo)

The model input is a (1,192,192,3) image and the output is a (1,192,192,14) heatmaps array. The scale is a training parameter which helps in manipulation of the output dimensions. The centroid for each key point has been extracted by using argsmax. The (x,y) coordinates are obtained for each key point which can be concatenated into a single array of (28,1). 

So, the model has various parameters which can be set in the configurations file. The checkpoint file generated after training can be converted to pb file, which in turn can be converted to a tflite file for execution on an edge device. 

### 2. Action Recognition - 

The naive implementation of 2 cell LSTM network has been used similar to the [this](https://github.com/stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose-Input) implementation by stuarteiffert. 

Training - 

For training the model 3 datasets have been considered i.e. [DRONES Lab dataset](http://drones.cse.buffalo.edu/lab/), [Berkeley MHAD Dataset](http://tele-immersion.citris-uc.org/berkeley_mhad), and [NTU RGB-D Dataset](http://rose1.ntu.edu.sg/Datasets/actionRecognition.asp). 

1. DRONES LAB Dataset
The DRONES Lab dataset is more focussed towards real-life scenarios, i.e. contains the video samples containing a lot of occlusions, low light scenes, and camera movement. This would be better to use as an endpoint when we have a good model performance on standard datasets. This particular dataset contains 7 classes. 

2. Berkeley MHAD Dataset
The dataset contains 11 actions performed by 12 subjects and all the sensor data, i.e. multiple cameras, accelerometer data, Microsoft Kinect data available. Since we are dealing with 2D pose estimation using only images we downloaded the complete video data for all the cameras. The Berkeley MHAD Dataset was processed. Since the data contained in the Berkeley MHAD dataset is Black and White i.e. .pgm files. For pose extraction, the images were converted to 3 channel by copying the same values to all the three channels. After trying the pose estimation multiple times it was clearly seen that the model did not seem to perform better on this particular dataset. The model used over here was the Pose Estimation model by edvardHua mentioned above. 

3. NTU RGB-D Dataset 
The NTU RGB-D dataset is a set of 60 actions performed by 40 subjects, and the data being collected from 5 angles i.e.(-90,-45,0,45,90). Along with the video data 25 keypoint 3D Skeletons, IR Depth maps are also available. For starters, we started working with the RGB videos for 4 actions i.e. throw, kick, jump, and salute. The actions are well separated in terms of limb movements. So testing the model for such a dataset would help understanding if there are any other bugs. The dataset has been trained using the above 2 cell LSTM network. 
To avoid subject bias the data was separated into 3 sets i.e. training, testing, and validation. There were no subjects overlap between the three. All the three sets contained pose extracted from separate users. 

***Following is the representation for the Confusion Matrix-***Following is the representation for the Confusion Matrix- 
 
![image](https://github.com/yash21saraf/ActivityRecognition/blob/master/images/NTUConfusion.png)

***Following is the training curve -*** 

![image](https://github.com/yash21saraf/ActivityRecognition/blob/master/images/NTUTraining.png)

>Class A = Throw, Class B = Kicking Something, Class C = Jump, Class D = Salute

***The model performance can be seen over here -*** 

[![Model Performance](https://img.youtube.com/vi/tCYAVXMYee0/0.jpg)](https://youtu.be/tCYAVXMYee0)

### Currently working on the following tasks - 
1. Implementing the pose estimation model and training the model using NTU RGB-D dataset by calculating 2D poses from 3D poses using projections. 
2. Writing the abstracted data-loaders using the current code for ease of access.
3. Looking into Hierarchical LSTM model for training the model. 
4. Different ways to remove bias by the distance of the subject from the camera, position in the frame. Once this part is done, will also focus on what if the subject is moving in the frame, camera movement and how to normalize these scenarios. 
5. Looking into Xiomi MACE preferred for Mobile Computing. 

## References - 

1. [Rapid-Rich Object Search (ROSE) Lab](http://rose1.ntu.edu.sg/Datasets/actionRecognition.asp)
2. [Berkeley MHAD \| Teleimmersion Lab](http://tele-immersion.citris-uc.org/berkeley_mhad)
3. [DRONES Lab](http://drones.cse.buffalo.edu/lab/)
4. [[1602.00134] Convolutional Pose Machines](https://arxiv.org/abs/1602.00134)
5. [[1312.4659] DeepPose: Human Pose Estimation via Deep Neural Networks](https://arxiv.org/abs/1312.4659)
6. [GitHub - cbsudux/awesome-human-pose-estimation: A collection of awesome resources in Human Pose estimation.](https://github.com/cbsudux/awesome-human-pose-estimation)
7. [GitHub - XiaoCode-er/Skeleton-Based-Action-Recognition-Papers: The paper list about skeleton-based action recognition.](https://github.com/XiaoCode-er/Skeleton-Based-Action-Recognition-Papers)
8. [GitHub - edvardHua/PoseEstimationForMobile: Real-time single person pose estimation for Android and iOS.](https://github.com/edvardHua/PoseEstimationForMobile)
9. [GitHub - stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose-Input: Activity Recognition from 2D pose using an LSTM RNN](https://github.com/stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose-Input)
10. [GitHub - cbsudux/awesome-human-pose-estimation: A collection of awesome resources in Human Pose estimation.](https://github.com/cbsudux/awesome-human-pose-estimation)
11. [Deep Learning for Videos: A 2018 Guide to Action Recognition](http://blog.qure.ai/notes/deep-learning-for-videos-action-recognition-review#t3d)