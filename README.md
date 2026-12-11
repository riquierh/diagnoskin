# Diagnoskin

> Skin diagnosis from a photo and personalized cosmetic product recommendations.

Diagnoskin analyzes a photo of the user's face to determine their skin type. It also reads what the user writes to identify their needs and concerns. Together, these two analyses build a **user profile**. A recommendation system trained on **more than one million customer reviews** of cosmetic products then uses this profile to suggest suitable products.

This repository contains the data and machine learning side of the project: data preparation, model training, prediction and API. The user interface lives in the [`diagnoskin-front`](../diagnoskin-front) repository.

Built as part of Le Wagon's Data Science & AI bootcamp.

---

## Table of contents

- [How it works](#how-it-works)
- [The models](#the-models)
- [Data](#data)

---

## How it works

The project combines two processing pipelines that feed a single user profile.

```
            IMAGE                                   TEXT
        user's photo                          user's sentence
             │                                       │
           crop                                    clean
             │                                       │
        preprocess                              preprocess
             │                                       │
        prediction                               embedding
             │                                       │
         skin type                           needs / concerns
             └──────────────┐       ┌────────────────┘
                            ▼       ▼
                          USER PROFILE
                                │
                                ▼
                    RECOMMENDATION SYSTEM
              (trained on 1M+ customer reviews)
                                │
                                ▼
                 recommended cosmetic products
```

1. **Image pipeline**: the photo is cropped to the face and preprocessed (resizing, normalization). A deep learning model then predicts the skin type.
2. **Text pipeline**: the user's description is cleaned and preprocessed. It is then turned into an embedding to extract the user's needs and concerns.
3. **Recommendation**: the system matches the resulting profile against the review database to rank the most relevant products.

---

## The models

### 1. Skin type classification (image)

|                   |                                                      |
| ----------------- | ---------------------------------------------------- |
| **Task**          | Image classification                                 |
| **Input**         | Photo of the face                                    |
| **Output**        | Skin type: dry / oily / combination / normal         |
| **Architecture**  | `Transfer learning on a pre-trained model - ResNet50 |
| **Preprocessing** | Face crop → resizing → normalization                 |

### 2. Needs detection (text)

|            |                                                   |
| ---------- | ------------------------------------------------- |
| **Task**   | Extract needs and concerns from free text         |
| **Input**  | Sentence written by the user                      |
| **Output** | Needs / concerns: hydration, blemishes, wrinkles… |
| **Method** | Cleaning → preprocessing → embedding              |

### 3. Recommendation system

|                   |                                                   |
| ----------------- | ------------------------------------------------- |
| **Task**          | Recommend cosmetic products suited to the profile |
| **Training data** | 1M+ customer reviews of cosmetic products         |
| **Input**         | User profile (skin type + needs)                  |
| **Output**        | Ranked list of products                           |
| **Method**        | Embedding similarity                              |

---

## Data

| Dataset         | Content                               | Source       | Size               |
| --------------- | ------------------------------------- | ------------ | ------------------ |
| Skin images     | Face photos labeled by skin type      | Hugging Face | 2,000 photos       |
| Product reviews | Customer reviews of cosmetic products | Hugging Face | 1,000,000+ reviews |

> Raw data is not versioned in this repository.
