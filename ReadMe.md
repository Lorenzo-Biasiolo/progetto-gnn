# Install the environments
1. PyG: please refer to https://www.bilibili.com/video/BV1HA411Q7AJ?p=1&vd_source=49692c02682a03da705fafe91e933f2b
2. networkx
3. opencv
4. scipy
5. scikit-learn
6. numpy
7. pytorch

#I primi 3/4 sono i piu importanti, sono le priorita'. 

# TODO (1)
Currently we cannot reach overfitting on training dataset.
I find that for imposter pairs in the training set, the model has a very high probability of mistakenly matching them as genuine. In contrast, for genuine pairs in the training set, the model generally assigns highly accurate scores.
therefore, we should try our best to reach overfitting on the training dataset
we can try to use hard sample mining to exploit the imposter pairs. 
The imposter pairs play a more critical role during training.

# TODO (2)
Currently, if we use only the part of the network before self.gnn (i.e., prior to the cross-attention module) for feature extraction, I've observed that the extracted features lack discriminability—they cannot effectively distinguish between genuine and imposter pairs.
We could try pre-training this feature extraction backbone using a classification-based objective before feeding features into the cross-attention GNN. This way, even without the cross-attention module, the extracted features would already possess strong discriminative power, which would greatly benefit large-scale 1:N matching scenarios.


# TODO (3)
The spatial expressiveness of PPFConv is limited—it can only explicitly model pairwise spatial relationships between points. To capture higher-order spatial interactions beyond point pairs, we instead adopt graph neural networks such as EGNN or SE(3)-Transformer, which are capable of representing more complex spatial relations. The SE(3)-Transformer can be implemented using the e3nn package.

# TODO (4)
We should adjust the loss function to produce smoother matching scores at test time—avoiding the current issue where genuine pair scores are clustered extremely close to 1 (e.g., 0.9999). Instead, the model should differentiate within genuine pairs: highly similar genuine pairs should receive higher scores than less similar (but still genuine) ones. This is consistent with real-world fingerprint verification systems like VeriFinger, where genuine match scores typically range from the 80s to over 1000, reflecting varying degrees of similarity.

# TODO
try to use radius graph construction to replace knn graph construction, and see which is better

# TODO
Please address the issue in the training data where the maximum padding limit is set to 100—can we change it to an unrestricted (dynamic) upper bound?
Currently, there are no templates in the training data containing more than 100 minutiae. As a result, when evaluating on the ZJU dataset, performance degrades significantly for templates with over 100 minutiae.
For padded regions, ensure they are zeroed out before propagation.

# TODO
try to use TPS for template data augmentation, and see whether TPS-augmentation can improve the matching performance



