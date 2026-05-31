
Overview
The task is to train an image segmentation model that aims to identify the ETH mugs in a given picture. See the instructions below for a detailed description of the project. Alternatively find the instruction document here (Password: SML2026). Please read it thoroughly before you start.

The use of pretrained models is strictly prohibited, including for feature extraction, representation learning, and model training. We make no restrictions on which libraries can be used otherwise.

To join the competition, you must use an email address from the following domains:

ethz.ch
mavt.ethz.ch
student.ethz.ch
Important: If you choose to work in groups, please note that this decision is final. If any issues arise within your group, please try to resolve them internally before contacting us. If you do need to reach out, please do so as early as possible. Your group will have five final submissions. If the group cannot agree on these, each member may select one submission of their choice.

Cluster Usage: This guide may be helpful if you choose to work with the cluster, we do not guarantee the correctness of this guide. For the official information refer to the student cluster website

Start

4 days ago
Close

a month to go
1. Introduction
The tranquil campus of ETH Zurich has been hit by a storm, causing a sudden disappearance of cherished ETH- and Zurich-themed merchandise. These items have seemingly got scattered around various locations at ETH. However, there are some customers who are waiting for their merchandise to be delivered. Among the lost items, there are some coffee mugs with the ETH logo (Fig. 1a), some t-shirts with the ETH logo (Fig. 1b), and some other coffee mugs with the Zurich cantonal flag (Fig. 1c). The most urgent task is the delivery of the ETH mugs - and your task is to find and identify the ETH mugs in images taken at ETH.

Figure1: Collection of ETH and Zurich-themed merchandise
/Users/lucasetter/Documents/SML_2/Figures/Figure1.png

You can help us by training an image segmentation model that aims to identify the ETH mugs in a given picture. More specifically, the task here is binary image segmentation. Given an RGB input image (Fig. 2a), the output should be a binary mask of the same dimensions (Fig. 2b), in which each image pixel that belongs to an ETH mug is assigned the value 1 in the segmentation mask, and the rest of the pixels are assigned the value 0.

Figure2
/Users/lucasetter/Documents/SML_2/Figures/Figure2.png

You are asked to propose an approach for this problem, and compare it with at least one other approach (that can be e.g., the u-net you will see in the lecture). Also, you have to evaluate at least two different configurations (E.g., depth or width of a network you are using).

2. Data
2.1 Data Sets
In the train_data folder, there are images (in the sub-folder rgb) and their corresponding ground truth (GT) segmentation maps (in the sub-folder masks). You can use these images while developing and training your model. The test images can be found in the test_data folder. Note that in this folder, only the images are provided (in the rgb subfolder). You need to use your trained model to predict the masks for these images.

2.2 Encodings
Each RGB image I has the resolution of 378×252, and can be loaded as an array of dimension 252 × 378 × 3. Each GT segmentation mask Mgt is an array of dimension 252 × 378, and the value of each element in the array is in {0, 1}. The values are assigned in the following way:

Mgt[i, j] =

0; if pixel I[i, j] does not belong to an ETH mug
1; if pixel I[i, j] belongs to an ETH mug
3. Implementation
For the implementation of the model we will use the PyTorch deep learning framework in Python. The PyTorch library comes with simplified methods and classes for setting up a dataloader, setting up the model and training the model. You will not need to implement any of the lower level algorithms such as backpropagation. You can also use architectural building blocks such as convolutional layers and fully connected layers directly from PyTorch. Similar to the project 1, you will simply need to use the existing functions and models in a correct way, and adapt them to your data. This could mean modifying existing architectures, adding data augmentation steps, and tuning the parameters of your training pipeline.

3.1 Project Folder
The project folder we have provided you with comes with a number of files and can be downloaded from Kaggle. Here is a short description for each:

README.md: A file containing further instructions on technical details for setup and executing your code.
eth_mugs_dataset.py: In this file, you will need to define your own DataSet class which will load your data. You can also define any preprocessing in this class. We recommend you follow the given structure in this template. Check out the following link for more information: here.
train.py: In this file, you will need to define your own neural network and design a training loop which makes this network learn how to produce the segmentation masks. This loop saves the parameters of the neural network after each epoch. This is called checkpointing. Please see the README.md for more information on how to run this file.
utils.py: This file contains some helper functions.
datasets: This folder contains the training and test data introduced before.
eth_mugs_dataset_simplistic, unet_simplistic and train_unet_simplistic: contains a very simple implementation based on the unet architecture you have seen in the lecture. It is intended for you as example of the entire process, however the model has a very bad performance.
Instructions_GoogleColab.ipynb: A file describing the specifics of running the project on Google colab.
3.2 Restrictions
You are free to use any network architecture --- be it examples and ideas from the lecture, the exercise groups, or anything you find on the internet. However, you are not allowed to use any pre-trained model. Only solutions from models that you have trained yourself using the provided datasets will be considered valid.

3.3 Compute Infrastructure
You are free to run the project on any infrastructure. Note that JupyterHub will most likely not have enough resources, or be very slow to train your model (however details depend on the model you design). We have set up an environment on the GPU cluster run by the IT support group of the computer science department. Alternatively, you might also use an online service such as Google colab (offers powerful GPUs for training and inference, but sometimes supply is limited). Furthermore, depending on your what device you have, running the project locally might also be a good option (especially if your computer has a GPU).

GPU Cluster by D-INFK
You can find the most relevant information and instructions here: https://www.isg.inf.ethz.ch/Main/HelpClusterComputingStudentCluster. If you use the cluster, the training and test data is available (read-only) in the directory sml_data/datasets - so if you only need read-access, you don't need to copy this data anywhere. Also, you find the example templates as well as a (very simple) implementation using the simplistic unet as discussed in class. Feel free to modify whatever you think is reasonable on these files; they are just intended as an example for how to run the code on the cluster. Note that you will not be able to save anything in this folder.

Using Jupyter Notebook Go to https://student-jupyter.inf.ethz.ch/, login with your ETH credentials, and choose sml as both course and environment. You will get to your home directory (see Figure 3); on the left side you will see a folder sml_data (the other folders are not yet there when you login the first time). You can click on this folder, open the files you would like to see, and then copy them into your home directory ("File" -> "Save Notebook as"). To run the provided simplistic unet, copy the files eth_mugs_dataset_simplistic.py, train_unet_simplistic.ipynb, train_unet_simplistic.py, unet_simplistic.py and utils.py to your home directory. Then, open train_unet_simplistic.ipynb to run the provided sample implementation using the simplistic unet architecture.

Figure3
/Users/lucasetter/Documents/SML_2/Figures/Figure3.png

Note that the jupyter server will restart after 60 minutes. You see the count-down in the bottom middle of your browser window. Save the notebooks before it reaches 0, so you can restart the server and continue your work. For longer computations, we recommend you submit your job to the scheduling system.

Console Access and Batch Submission System To login to a login node for the cluster, open a console window and type in:

ssh <eth-user-name>@student-cluster.inf.ethz.ch
If you want to use the prepared environment, you have to first activate it using the following command (note the dot):

. /cluster/courses/sml/jupyter/bin/activate
Use the commands cp sml_data/*.py . and cp sml_data/my_job.sh . to copy the files to your home directory. Note that my_job.sh is only available on the cluster and is not included in the project folder download. Using sbatch my_job.sh will submit a job into the queuing system.

After completing the run, the file vi slurm-<jobID>.out will contain all the console output your job created. Every student that was enrolled in the SML course in mid-April should have access to the GPU cluster, and gets a budget of 50 GPU hours for batch jobs and 50 GPU hours to run Jupyter notebooks. If you do not have access to the cluster, please reach out to Andreas Streich.

4. Tips for Solving this Project
4.1 Creating Splits
When training models and evaluating different hyperparameters and model architectures, be careful not to do overfitting. It is common practice in machine learning to divide the data in train, validation, and test splits. The train split is used to learn the parameters of the model while the validation split is used to decide on the hyper-parameters of the model.

For this project, you will get a set of labeled data train_data, and a second set of data called test_data without labels. If you need further splits of the data, please create them yourself, and document your splitting strategy.

4.2 Preprocessing Data
Once you have your data divided in train and validation splits, the next step is to preprocess the data you load in the dataloader by applying different types of transformations to them.

Normalization: You might need to consider whether or not you should normalize the color values of your image before passing it as an input to your model so features are scaled in a common range.
Augmentation: You can consider applying data augmentation functions (you can take a look at this link) to your images. Don't forget that some augmentation functions will need you to apply the same transform to the GT mask as well (e.g., if you rotate the RGB image, the positions of the mugs change).
5. Grading
After the deadline, your model will be evaluated on a private test set that is hidden from you. We use the mean Intersection-over-Union (IoU) of your predicted segmentation masks with the ground truth masks to grade your submission.

5.1 Intersection-over-Union (IoU)
The evaluation metric is the Intersection-over-Union (IoU), which is defined as the following:

IoU = Area of Intersection / Area of Union (1)

In Fig. 4, we illustrate the computation of the IoU metric. For our segmentation task, the IoU will be computed between the ground truth segmentation mask and your predicted segmentation mask. In that case, pixels that are assigned the value 1 in your predicted mask will be one set, and the pixels that are assigned the value 1 in the ground truth mask will be another set. The area of intersection of these two sets is defined as the number of pixels (i, j) such that Mgt[i, j] = 1 and Mpred[i, j] = 1. The area of union of these two sets is defined as the number of pixels (i, j) such that Mgt[i, j] = 1 or Mpred[i, j] = 1.

Figure4
/Users/lucasetter/Documents/SML_2/Figures/Figure4.png

5.2 Grade Thresholds
The baseline for a 1.0 on the private test set is 0.10 IoU.
The baseline for a 4.0 on the private test set is 0.80 IoU.
The baseline for a 6.0 on the private test set is 0.90 IoU.
6. Submitting Your Prediction
6.1 Submission to Kaggle
To evaluate your model, you must submit a CSV file to Kaggle, which includes the following two columns:

ImageId (str): a four-digit image ID which is the prefix of the filename (e.g., "0001" for "0001_rgb.jpg").
EncodedPixels (str): Run-length encoding of the predicted binary mask.
You can use the save_predictions() function provided in utils.py to generate your submission file in this format. After submitting to Kaggle, you will receive an IoU score on Kaggle's public leaderboard (calculated using only a subset of test images). Your final grade will be based on your score from the private leaderboard, which is not visible until the project ends.

6.2 Submission to Moodle
Per group: Only one member of each group should upload a .zip file containing:

Source code, containing all program code (not including libraries) needed to run your model.
Model checkpoint, containing all parameters of your model.
Please make sure that the group name in the file name matches your group name on Kaggle.

Per person: Each student must individually write and submit their own project description (max 600 words). This must be your own writing demonstrating your personal understanding of the project --- copying or sharing descriptions within a group is not allowed.