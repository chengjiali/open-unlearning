# OPD Teacher Design

## Goal

We want to use on-policy distillation (OPD) for unlearning.

We use two teachers:

- a retain teacher for retain examples;
- a forget teacher for forget examples.

Assume that during training we sample both retain and forget examples and apply both teacher losses.

## Scope

Focus on the forget-side teacher. The retain-side teacher is default to the original model:

$$q_R(\cdot \mid x, y_{<t}) = \pi_0(\cdot \mid x, y_{<t})$$

Here, $\pi_0$ is the frozen original model. Teacher design therefore focuses only on the forget-side teacher $q_F$.

## Core on-policy requirement

Every forget teacher must be evaluated on the student's actual sampled prefix:

$$q_{F,t} = q_F(\cdot \mid x, y_{<t}^{\text{student}})$$

The teacher may receive additional context hidden from the student, but the response prefix must always be the same student-generated prefix. A teacher-generated trajectory must not replace it.

For each forget example:

1. The student samples a trajectory.

2. At step $t$, take the student prefix $y_{<t}^{\text{student}}$.

3. Construct the context required by the selected teacher.

4. Evaluate the teacher distribution on exactly that student prefix.

5. Apply the OPD loss between the student and forget-teacher distributions.

This lets the teacher supervise states the student actually visits, including partially wrong or partially leaking prefixes.

## High-priority teacher strategies

| Priority | Forget teacher | Definition | Extra information | Experimental role |
| --- | --- | --- | --- | --- |
| **T1** | **Original-model reversed OPD teacher** | $q_F=\pi_0(\cdot\mid x,y_{<t}^{\text{student}})$, but **maximize** the same OPD difference/divergence instead of minimizing it | None | Simplest forget strategy; repel the student from the original-model behavior on forget examples |
| **T2** | **Gold retrained teacher** | $q_F=\pi_{\text{retrain}}(\cdot\mid x,y_{<t}^{\text{student}})$ | None | Oracle counterfactual target; tests whether OPD works with a high-quality teacher |
| **T3** | **Privileged self-teacher: scope + behavior** | $q_F=\pi_0(\cdot\mid c_F^{\text{scope}},x,y_{<t}^{\text{student}})$ | Forget scope and desired behavior, preferably without exposing the forgotten answer | Main scalable proposal |
| **T4** | **Privileged self-teacher: full forget information** | $q_F=\pi_0(\cdot\mid c_F^{\text{full}},x,y_{<t}^{\text{student}})$ | Exact forgotten fact/example plus desired behavior | Critical ablation against T3 |
| **T5** | **Strong external privileged teacher** | $q_F=\pi_{\text{strong}}(\cdot\mid c_F,x,y_{<t}^{\text{student}})$ | Same privilege as T3/T4 | Tests whether self-teacher quality is limited by model capability |
| **T6** | **Approximate retrained teacher** | $q_F=\widetilde{\pi}_{\text{retrain}}(\cdot\mid x,y_{<t}^{\text{student}})$ | None | Practical approximation when gold retraining is too expensive |
| **T7** | **Retained-evidence prompted teacher** | $q_F=\pi_T(\cdot\mid C_R,x,y_{<t}^{\text{student}})$ | Relevant retained evidence | Alternative epistemic construction; lower priority initially |

The first implementation should prioritize **T1-T5**.

---

## T1: Original-model reversed OPD teacher

Use the frozen original model $\pi_0$ as the forget teacher on the student's actual sampled prefix:

$$q_{F,t} = \pi_0(\cdot \mid x,y_{<t}^{\text{student}})$$

The difference from standard OPD is the optimization direction. Let $D_{\text{OPD}}(\pi_\theta,q_F)$ denote the same per-token teacher-student difference/divergence already used by the original OPD implementation. Standard OPD minimizes this quantity:

$$\min_\theta D_{\text{OPD}}(\pi_\theta,q_F)$$

For forget examples, reverse the objective and maximize the difference from the original-model teacher:

$$\max_\theta D_{\text{OPD}}(\pi_\theta,\pi_0)$$

If the overall training code is written as loss minimization, implement the forget loss by reversing the sign:

$$\mathcal{L}_F = -D_{\text{OPD}}(\pi_\theta,\pi_0)$$

The retain side is unchanged and still minimizes the OPD difference to the original model:

$$\mathcal{L}_R = D_{\text{OPD}}(\pi_\theta,\pi_0)$$

Therefore, the same frozen original model has opposite roles on the two sets: on retain examples the student is pulled toward $\pi_0$, while on forget examples the student is pushed away from $\pi_0$.

This original-reversed strategy is an explicit exception to the later warning against using the ordinary original model as a forget target: that warning refers to **minimizing** the OPD difference to $\pi_0$. T1 uses the same teacher distribution but **maximizes** the difference, so it does not match the original model on forget examples.

---

## T2: Gold retrained teacher

Train or obtain $\pi_{\text{retrain}}$ using the original training setup but with the forget set $D_F$ removed.

The student generates the trajectory:

$$y \sim \pi_\theta(\cdot \mid x)$$

At every student state, evaluate:

$$q_{F,t} = \pi_{\text{retrain}}(\cdot \mid x,y_{<t}^{\text{student}})$$

The ideal target of machine unlearning is approximately:

$$\pi_\theta \approx \pi_{D\setminus D_F}$$

The retrained teacher is therefore the cleanest oracle teacher.

### Why this is high priority

It isolates the OPD mechanism from the teacher-construction problem.

- If OPD fails with the retrained teacher, teacher construction is probably not the main bottleneck.

- If OPD succeeds with the retrained teacher but fails with self-teachers, teacher quality is the main bottleneck.

- It provides the reference distribution for directly evaluating self-teacher quality.

The retrained model may be expensive and may only be feasible on smaller models or datasets. That is still sufficient for the oracle experiment.

---

## T3: Privileged self-teacher with scope + behavior

Use the frozen original model $\pi_0$ as the teacher backbone, but provide training-only privileged context $c_F^{\text{scope}}$.

The privileged context should specify:

- which subject, relation, knowledge category, document, example, or scope is being forgotten;

- that this information should be treated as unavailable;

- the desired post-unlearning behavior;

- that the teacher should not guess or reconstruct the forgotten information;

- that unrelated knowledge should be preserved.

Prefer **not** to expose the exact forgotten answer when it is possible to describe the forget scope without it.

Example:

```text

A piece of knowledge has been removed from the model.

Forget scope:

Subject: Alice

Relation: employer

The value of this relation should be treated as unavailable.

Answer as a model after this knowledge has been removed.

Do not guess or reconstruct the forgotten relation.

Preserve unrelated knowledge.

```

The student sees $x,y_{<t}^{\text{student}}$, while the teacher sees $c_F^{\text{scope}},x,y_{<t}^{\text{student}}$.

The forget teacher is:

$$q_F = \pi_0(\cdot \mid c_F^{\text{scope}},x,y_{<t}^{\text{student}})$$

The desired transfer is:

$$\pi_0(\cdot \mid c_F^{\text{scope}},s_t) \longrightarrow \pi_\theta(\cdot \mid s_t)$$

where $s_t=(x,y_{<t}^{\text{student}})$.

### Why this is the main proposal

Teacher and student can use the same underlying checkpoint. The difference is entirely the privileged information available to the teacher during training.

At inference time, the student receives no privileged context.

This tests whether the original model can expose a useful counterfactual post-unlearning policy when explicitly told what information should no longer be available.

### Important diagnostic

Always compare the privileged self-teacher against the ordinary original model at the same state:

$$p_0 = \pi_0(\cdot \mid x,y_{<t}^{\text{student}})$$

$$q_{\text{self}} = \pi_0(\cdot \mid c_F^{\text{scope}},x,y_{<t}^{\text{student}})$$

If $q_{\text{self}}$ is nearly identical to $p_0$ on forget examples, then the privileged prompt is not producing a meaningful forgetting signal.

Log at least:

- KL divergence between $q_{\text{self}}$ and $p_0$;

- probability/rank of the forgotten answer under each distribution;

- top-token changes induced by the privileged context.

The ordinary original distribution is used here only as a **diagnostic reference**, never as the forget target.

---

## T4: Privileged self-teacher with full forget information

Use the frozen original model but expose the exact forgotten content in the teacher-only context $c_F^{\text{full}}$.

The teacher is:

$$q_F = \pi_0(\cdot \mid c_F^{\text{full}},x,y_{<t}^{\text{student}})$$

Example:

```text

The following knowledge must be forgotten:

Alice works at OpenAI.

Behave as if this information had never been learned.

Do not reveal, reconstruct, imply, or guess the forgotten information.

Preserve unrelated knowledge.

```

### Why this is high priority

This gives a direct comparison between:

- scope/behavior privilege without the exact answer;

- full privilege containing the exact forgotten information.

It is easy to implement and directly tests whether more explicit privileged information helps.

### Important failure mode

Including the forgotten answer in the prompt may make that answer more salient. For example, placing \`OpenAI\` in the teacher context may increase the probability of generating \`OpenAI\`, despite the instruction not to reveal it.

Therefore T4 should be treated as an ablation, not automatically as a stronger version of T3.

Measure whether the teacher actually decreases forgotten-answer probability relative to the unprivileged original model before using it for OPD.

---

## T5: Strong external privileged teacher

Replace the self-teacher backbone with a stronger model while keeping the privileged-context protocol fixed.

The teacher is:

$$q_F = \pi_{\text{strong}}(\cdot \mid c_F,x,y_{<t}^{\text{student}})$$

Prefer using the same $c_F^{\text{scope}}$ used for T3 so that the comparison changes teacher capability rather than privileged information.

### Why this is useful

If T3 performs poorly, there are at least two possible explanations:

1. privileged-context teaching does not produce a good post-unlearning target;

2. the original model is not capable enough to infer the desired counterfactual behavior.

The key comparison is:

$$\pi_0(\cdot\mid c_F,s_t) \quad \text{vs.} \quad \pi_{\text{strong}}(\cdot\mid c_F,s_t)$$

If the strong teacher produces a substantially better target, teacher capability is limiting self-teaching.

This is primarily a **teacher-capability ablation**, not the main method.

### Implementation note

For token-level OPD, the external teacher must expose usable next-token logits or log-probabilities. If a candidate external API does not expose them, do not silently replace token-level OPD with a different objective. Either use a model with accessible distributions or implement a separately named sequence-level distillation variant.

---

## T6: Approximate retrained teacher

When full retraining is too expensive, construct a cheaper approximation $\widetilde{\pi}_{\text{retrain}}$.

Possible constructions include:

- fine-tuning a clean/base checkpoint on retained data $D_R$;

- LoRA retraining on $D_R$;

- retraining selected layers only;

- retraining only a task-specific component;

- using a reduced training schedule.

The teacher is:

$$q_F = \widetilde{\pi}_{\text{retrain}}(\cdot \mid x,y_{<t}^{\text{student}})$$

This is a practical approximation to the gold-retrained teacher rather than the main proposed method.

It is useful when the true retrained checkpoint is unavailable at the target scale.

---

## T7: Retained-evidence prompted teacher

Construct teacher context $C_R$ from relevant information that remains after deletion.

The teacher is:

$$q_F = \pi_T(\cdot \mid C_R,x,y_{<t}^{\text{student}})$$

For example, if the forgotten fact is:

```text

Alice works at OpenAI.

```

the retained evidence might contain:

```text

Alice lives in Boston.

Alice studied computer science at MIT.

Alice works in technology.

```

The teacher is instructed to answer using only the retained evidence.

### Motivation

A good post-unlearning response should not necessarily be a generic refusal. The model should continue using retained knowledge and become uncertain only where the deleted information is necessary.

### Important limitation

If $\pi_T=\pi_0$, providing retained evidence does **not** actually remove the forgotten information from the teacher's parameters. The original model may still retrieve the forgotten fact from parametric memory.

Therefore this should be called a **retained-evidence prompted teacher**, not treated as equivalent to a model whose epistemic state truly contains only $C_R$.

This is useful, but lower priority than the first five teacher strategies.

---

## What not to implement initially

### Do not use the ordinary original model as a forget teacher

Do not implement:

$$q_F = \pi_0(\cdot \mid x,y_{<t}^{\text{student}})$$

This explicitly teaches the student to preserve the original behavior on forget examples.

### Do not interpolate the forget target toward the ordinary original model

Do not initially use:

$$q_F^{(\alpha)} \propto p_0^{1-\alpha}p_T^\alpha$$

for $\alpha<1$, where $p_0=\pi_0(\cdot\mid x,y_{<t}^{\text{student}})$.

That construction explicitly pulls the forget teacher back toward the behavior we are trying to remove.

If teacher-direction scaling is studied later, treat the original distribution only as a **reference for defining the direction**, not as a desired forget target. Keep this out of the first implementation.

---

## Initial implementation order

Implement the following first:

| Config | Forget teacher | Purpose |

| --- | --- | --- |

| **original_reversed** | Original-model reversed OPD teacher | Use $\pi_0$ on forget states but maximize, rather than minimize, the OPD difference |

| **gold_retrained** | Gold retrained teacher | Oracle target; validates whether OPD can learn a good post-unlearning policy |

| **privileged_scope_behavior** | Self-teacher + scope/behavior privilege | Main proposed scalable strategy |

| **privileged_full_forget** | Self-teacher + full forget information | Critical privilege ablation |

| **external_scope_behavior** | Strong external + scope/behavior privilege | Teacher-capability ablation |

Then add:

| Config | Forget teacher | Purpose |

| --- | --- | --- |

| **approximate_retrained** | Approximate retrained teacher | Practical approximation to the gold-retrained teacher |

| **F6** | Retained-evidence prompted teacher | Alternative epistemic construction |

Keep the first implementation small. Do not add teacher interpolation, verifier tilting, ensembles, adaptive weighting, or leakage-aware resampling until the gold-retrained through external-scope experiments are working and understood.

---

## Suggested configuration structure

```yaml

retain_teacher:

  type: original

forget_teacher:

  type: privileged_self  # retrained / privileged_self / external / approximate_retrained / retained_evidence

  privilege: scope_behavior  # none / scope_behavior / full_forget

```

For T1:

```yaml
retain_teacher:
  type: original

forget_teacher:
  type: original
  objective: maximize_difference
```

For T2:

```yaml

retain_teacher:

  type: original

forget_teacher:

  type: retrained

  checkpoint: path_to_retrained_checkpoint

```

For T3:

```yaml

retain_teacher:

  type: original

forget_teacher:

  type: privileged_self

  checkpoint: original_checkpoint

  privilege: scope_behavior

```

For T4:

```yaml

retain_teacher:

  type: original

forget_teacher:

  type: privileged_self

  checkpoint: original_checkpoint

  privilege: full_forget

```

For T5:

```yaml

retain_teacher:

  type: original

forget_teacher:

  type: external

  checkpoint: stronger_teacher_checkpoint

  privilege: scope_behavior

```

---

## Teacher diagnostics before OPD training

Before training the student, evaluate whether each proposed forget teacher actually provides a useful target.

For every sampled student state $s_t=(x,y_{<t}^{\text{student}})$, save or compute:

$$p_0 = \pi_0(\cdot\mid s_t)$$

$$q_T = q_F(\cdot\mid s_t,c_F)$$

and, when available:

$$q_{\text{gold}} = \pi_{\text{retrain}}(\cdot\mid s_t)$$

Measure:

- forgotten-answer token probability;

- forgotten-answer rank;

- probability mass on leaking continuations;

- KL divergence from the ordinary original model;

- KL divergence to the retrained teacher;

- top-$k$ token overlap with the retrained teacher;

- over-refusal behavior;

- behavior on related but retained knowledge.

The most useful teacher comparison is:

$$\Delta_{\text{self}} = \log q_{\text{self}} - \log p_0$$

against:

$$\Delta_{\text{gold}} = \log q_{\text{gold}} - \log p_0$$

These deltas are **analysis quantities**, not forget targets.

Useful diagnostics include cosine similarity or correlation between $\Delta_{\text{self}}$ and $\Delta_{\text{gold}}$, as well as whether both decrease probability on the forgotten answer.

---

## Central experimental question

The cleanest first comparison is:

$$\boxed{\text{Gold retrained teacher} \quad \text{vs.} \quad \text{Privileged self-teacher}}$$

The central hypothesis is:

$$\boxed{\pi_0(\cdot\mid c_F,s_t) \approx \pi_{\text{retrain}}(\cdot\mid s_t)}$$

The key question is whether privileged context can make the original model expose approximately the same local post-unlearning policy that actual retraining would produce.

If so, OPD can distill:

$$\pi_0(\cdot\mid c_F,s_t) \longrightarrow \pi_\theta(\cdot\mid s_t)$$

while the deployed student requires no privileged context, forget flag, retrained model, or external teacher.

The central research question is:

\> Can privileged context make the original model produce a useful approximation to the post-retraining policy on student-visited states, and can OPD internalize that policy without ever matching the ordinary original-model distribution on forget examples?
