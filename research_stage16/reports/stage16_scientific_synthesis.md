# Beyond In-Domain Performance: Investigating Neutral-Sentiment Failures and Cross-Dataset Reliability in Bangla Sentiment Classification


## Status

Preliminary manuscript evidence package. Not a submission-ready manuscript.

## Research questions

1. How does performance change when BECS-trained sentiment models are evaluated on external datasets?
2. Which sentiment boundaries account for the largest proportion of errors?
3. Do additional architectural components consistently improve performance relative to capacity-matched controls?
4. How does probability calibration change under dataset transfer?

## Cohorts

BECS reconstructed development training: 9,204 samples.

BECS development validation: 1,840 samples.

BECS internal test: 1,849 samples.

Audited SentNoB external cohort: 13,408 samples.

Audited SentiGOLD external cohort: 69,983 samples.

## Principal comparative results

```
           dataset                    system  samples  accuracy  macro_f1  macro_precision  macro_recall      nll    brier      ece
BECS_internal_test       base_large_standard     1849  0.811249  0.811901         0.812246      0.811791 0.484288 0.275384 0.053081
BECS_internal_test     three_member_standard     1849  0.810708  0.810910         0.813829      0.808656 0.477057 0.272860 0.053448
BECS_internal_test                BanglaBERT     1849  0.804218  0.805307         0.809714      0.801939 0.527409 0.293442 0.090388
BECS_internal_test proposed_prototype_family     1849  0.803678  0.804210         0.802762      0.806137 0.548210 0.296858 0.095082
BECS_internal_test               XLM-RoBERTa     1849  0.757166  0.756975         0.755528      0.758988 0.644558 0.354176 0.118973
BECS_internal_test                     mBERT     1849  0.751217  0.750865         0.749195      0.753615 0.744947 0.390332 0.133372
           SentNoB       base_large_standard    13408  0.607399  0.605194         0.637808      0.613079 0.982104 0.553447 0.157889
           SentNoB proposed_prototype_family    13408  0.603893  0.601888         0.635902      0.610485 1.202205 0.610556 0.233281
           SentNoB     three_member_standard    13408  0.601507  0.601805         0.643358      0.611736 1.008395 0.566173 0.178762
           SentNoB                BanglaBERT    13408  0.593004  0.595747         0.647823      0.608324 1.166887 0.627022 0.239853
           SentNoB               XLM-RoBERTa    13408  0.562202  0.558607         0.590202      0.567816 1.318042 0.666878 0.256745
           SentNoB                     mBERT    13408  0.525209  0.524084         0.561005      0.535063 1.385839 0.713259 0.275827
         SentiGOLD       base_large_standard    69983  0.616178  0.616938         0.690771      0.642476 0.847172 0.503405 0.097002
         SentiGOLD     three_member_standard    69983  0.613092  0.615734         0.702867      0.645446 0.855150 0.509650 0.115898
         SentiGOLD                BanglaBERT    69983  0.600146  0.604366         0.706847      0.638060 0.950974 0.557337 0.186054
         SentiGOLD proposed_prototype_family    69983  0.598588  0.600748         0.690106      0.629878 1.041397 0.578920 0.196884
         SentiGOLD               XLM-RoBERTa    69983  0.573511  0.571821         0.615118      0.590856 1.142613 0.616921 0.215781
         SentiGOLD                     mBERT    69983  0.479659  0.482315         0.541688      0.509170 1.389468 0.745351 0.276933
```

## Prototype ensemble results

```
           dataset                    system  samples  accuracy  macro_f1  macro_precision  macro_recall      nll    brier      ece
BECS_internal_test proposed_prototype_family     1849  0.803678  0.804210         0.802762      0.806137 0.548210 0.296858 0.095082
           SentNoB proposed_prototype_family    13408  0.603893  0.601888         0.635902      0.610485 1.202205 0.610556 0.233281
         SentiGOLD proposed_prototype_family    69983  0.598588  0.600748         0.690106      0.629878 1.041397 0.578920 0.196884
```

## Neutral-related error evidence

```
           dataset                    system  samples  errors  false_neutral  missed_neutral  polarity_reversal  neutral_related_error_fraction  true_neutral_fraction  predicted_neutral_fraction  false_neutral_rate_among_polar  missed_neutral_rate
BECS_internal_test proposed_prototype_family     1849     363            153             185                 25                        0.931129               0.386696                    0.369389                        0.134921             0.258741
           SentNoB proposed_prototype_family    13408    5311           3483            1156                672                        0.873470               0.235680                    0.409233                        0.339871             0.365823
         SentiGOLD proposed_prototype_family    69983   28092          23158            2909               2025                        0.927915               0.216567                    0.505909                        0.422383             0.191937
```

## Architectural experiments

The investigated architecture families did not establish consistent superiority on independent evaluation. CSE-Net and RAS-Net did not meet their development advantage criteria. Report the tested architectures as experimental approaches rather than state-of-the-art solutions.

```
architecture  candidate_f1  control_f1     delta    ci_low  ci_high            evaluation  superiority_established
     CSE-Net      0.816707    0.818054 -0.001347 -0.005913 0.003128  Repeated development                    False
     RAS-Net      0.806607    0.801302  0.005306 -0.003847 0.013998 Single-seed screening                    False
```

## Proposed manuscript organization

1. Introduction and motivation.
2. Related work on Bangla sentiment, cross-dataset transfer and calibration.
3. Dataset construction and overlap control.
4. Transformer baselines and experimental architecture families.
5. Evaluation protocol and statistical methods.
6. Internal and external discrimination results.
7. Neutral-boundary and polarity error analysis.
8. Calibration and architectural ablation results.
9. Limitations and implications.
10. Conclusion.

## Limitations

- External datasets were examined during earlier stages. They are not new prospective confirmation cohorts.
- SentNoB is an audited pooled external cohort, not its official test split alone.
- SentiGOLD five-class annotations were collapsed to three classes.
- Annotation conventions can differ across datasets.
- No human-verified label-noise rate has been established.
- Neutral-related error proportions are descriptive and depend on class distributions.
- Forced polarity uses known non-neutral membership and is a diagnostic, not a deployable classification score.
- Repeated development experiments create selection and multiplicity concerns.
- Pretraining contamination is not excluded.
- Publication novelty and architectural superiority remain unestablished.
- Cross-dataset evaluation alone is not novel.

## Remaining submission blockers

1. Verify original BECS source, license, annotation procedure and preprocessing.
2. Complete literature review beyond the three preliminary references.
3. Verify original external data provenance and permissible usage.
4. Consider independently annotated neutral-boundary evaluation.
5. Recover official SentNoB test-split metrics from archived predictions.
6. Select only claims supported by archived evidence.

## SentNoB original-split diagnostics

```
original_split                    system  samples  accuracy  macro_f1  macro_precision  macro_recall      nll    brier      ece
          test                BanglaBERT     1161  0.582257  0.586181         0.636575      0.596515 1.226963 0.657307 0.257658
          test               XLM-RoBERTa     1161  0.557278  0.555855         0.590339      0.563904 1.335960 0.675008 0.270214
          test                     mBERT     1161  0.521964  0.522094         0.555639      0.533854 1.429865 0.725148 0.291783
          test proposed_prototype_family     1161  0.589147  0.589691         0.624470      0.599403 1.275907 0.646033 0.261940
          test     three_member_standard     1161  0.593454  0.595404         0.633959      0.605555 1.063191 0.597212 0.197542
          test       base_large_standard     1161  0.596899  0.596098         0.624605      0.604053 1.037781 0.584134 0.178143
         train                BanglaBERT    11048  0.593954  0.596212         0.647399      0.609109 1.161901 0.624137 0.238703
         train               XLM-RoBERTa    11048  0.561912  0.558110         0.589567      0.567669 1.320315 0.667855 0.257228
         train                     mBERT    11048  0.524620  0.523327         0.560880      0.534744 1.383737 0.712658 0.275435
         train proposed_prototype_family    11048  0.605630  0.603052         0.636685      0.611952 1.195511 0.606726 0.231212
         train     three_member_standard    11048  0.601285  0.601030         0.642163      0.611035 1.004543 0.563669 0.178826
         train       base_large_standard    11048  0.607983  0.605188         0.637707      0.613151 0.978108 0.551020 0.157119
    validation                BanglaBERT     1199  0.594662  0.600183         0.663641      0.612819 1.154658 0.624279 0.237417
    validation               XLM-RoBERTa     1199  0.569641  0.565937         0.596174      0.573976 1.279748 0.649998 0.242173
    validation                     mBERT     1199  0.533778  0.533159         0.567391      0.540145 1.362577 0.707276 0.265315
    validation proposed_prototype_family     1199  0.602168  0.602524         0.639608      0.608328 1.192521 0.611500 0.232097
    validation     three_member_standard     1199  0.611343  0.614663         0.663915      0.624629 0.990830 0.559197 0.162718
    validation       base_large_standard     1199  0.612177  0.613575         0.651867      0.621627 0.965005 0.546095 0.146657
```
