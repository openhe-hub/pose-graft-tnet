# PoseGraft-TNet: A Hybrid Deep Learning Model for Pose Grafting

## Intro

* PoseGraft-TNet transfers motion from a source video onto a static reference character while preserving the character's unique body proportions.
* Instead of directly regressing keypoint coordinates, which often leads to unstable and anatomically incorrect results, this project uses a robust hybrid approach. A deep learning model, built upon a T-Net powered PointNet encoder, is trained to predict a simple yet crucial intermediate parameter: the limb scaling factor.
* During inference, this predicted scale is used by a deterministic CV-based function to reconstruct the final pose. This method guarantees structural correctness by combining the feature-learning power of deep networks with the stability of rule-based logic, effectively solving common issues like exploding coordinates and distorted limbs.
