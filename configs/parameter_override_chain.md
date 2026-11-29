# Parameter override chain

Later layers override earlier values for the same parameter:

```text
configs/trainer/finetune.yaml
  -> configs/trainer/<trainer>.yaml (including inherited trainers)
  -> configs/experiment/unlearn/<dataset>/default.yaml
  -> configs/experiment/unlearn/<dataset>/<specific_experiment>.yaml
  -> explicit Hydra arguments passed by the shell script
  -> effective runtime configuration
```

The specific-experiment layer applies when selected and inheriting the default experiment. For example, [OPD's opd_gold_retrained.yaml](/data_w/jiali/OPD-Unlearn/configs/experiment/unlearn/tofu/opd_gold_retrained.yaml) includes `/experiment/unlearn/tofu/default`, then supplies its teacher settings.

Learning-rate example:

| Layer | Value |
| --- | --- |
| TOFU default experiment | `1e-5` |
| `opd_gold_retrained.yaml` | No LR override; keeps `1e-5` |
| Explicit `trainer.args.learning_rate=5e-5`, if passed | `5e-5` wins |

In this repository's unlearning scripts, `LR=""` uses the `scripts/config.sh` sweep (`5e-5`, `1e-5`, `5e-6`); a nonempty `LR` selects one rate. The selected rate is passed as the final Hydra LR override.
