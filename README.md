# Cognitive Core

The two models from our blog post *Compression and Mechanistic Intervention*.

| Directory | Model | ARC-AGI-1 public evaluation, pass@2 |
| --- | --- | --- |
| [`300k_cogcore/`](300k_cogcore) | The 305,203-parameter neuro-symbolic model | 74.38% |
| [`19m_transformer/`](19m_transformer) | The 18,955,082-parameter looped transformer it was compressed from | 83.88% |

Each directory holds a model's weights (`model.pt`) and its inference code (`model.py`). [`arc/`](arc) is the evaluation protocol both scores were measured with: 80 augmented views of each test input, a vote over the decoded grids, likelihood rescoring of the leading candidates, and two attempts.

```
pip install torch numpy
git clone https://github.com/fchollet/ARC-AGI
python evaluate.py 300k_cogcore ARC-AGI/data/evaluation
python evaluate.py 19m_transformer ARC-AGI/data/evaluation
```

The architecture follows Mithil Vakde's [Looped mdlARC](https://github.com/mvakde/mdlARC).
