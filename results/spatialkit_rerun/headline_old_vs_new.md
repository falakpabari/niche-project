# 4480 headline table: submitted vs through spatialkit

Rows: 84. Units as printed (percent points for fractions, raw for ceilings/d2/d3). Rounding rule: beyond rounding = |new - old| > half a unit of the last printed digit.

- formula route (ceilings from stored split-half r through `spatialkit.ceiling(r, 'r2')`): 0 of 84 rows beyond rounding; max |diff| 2.22e-14
- re-derived route (ceilings re-estimated from the raw graph with spatialkit): 3 of 84 rows beyond rounding; max |diff| 0.250

| row | printed | old | new (formula) | new (re-derived) | diff re-derived | beyond rounding (formula / re-derived) |
|---|---|---|---|---|---|---|
| ceilingSplitHalfEighteen | 0.425 | 0.4253 | 0.4253 | 0.4239 | -0.0014 | no / YES |
| ceilingSplitHalfTwentyone | 0.411 | 0.4106 | 0.4106 | 0.4100 | -0.0006 | no / YES |
| ceilingSplitHalfTwentyfive | 0.292 | 0.2918 | 0.2918 | 0.2927 | +0.0009 | no / YES |
| ceilingSplitHalfThirtythree | 0.601 | 0.6014 | 0.6014 | 0.6013 | -0.0002 | no / no |
| dmWithinEighteen | 77 | 76.8780 | 76.8780 | 77.1275 | +0.2495 | no / no |
| dmWithinTwentyone | 85 | 85.3546 | 85.3546 | 85.4858 | +0.1312 | no / no |
| dmWithinTwentyfive | 79 | 79.2434 | 79.2434 | 79.0049 | -0.2385 | no / no |
| dmWithinThirtythree | 76 | 76.1157 | 76.1157 | 76.1357 | +0.0200 | no / no |
| dmLopoEighteen | 17 | 17.0789 | 17.0789 | 17.1344 | +0.0554 | no / no |
| dmLopoTwentyone | 63 | 63.1619 | 63.1619 | 63.2590 | +0.0971 | no / no |
| dmLopoTwentyfive | 30 | 30.0801 | 30.0801 | 29.9896 | -0.0905 | no / no |
| dmLopoThirtythree | 54 | 53.8322 | 53.8322 | 53.8463 | +0.0141 | no / no |
| ctxTrueEighteen | 55 | 55.2535 | 55.2535 | 55.4329 | +0.1793 | no / no |
| ctxTrueTwentyone | 90 | 90.2597 | 90.2597 | 90.3985 | +0.1388 | no / no |
| ctxTrueTwentyfive | 71 | 70.8338 | 70.8338 | 70.6206 | -0.2132 | no / no |
| ctxTrueThirtythree | 73 | 73.2819 | 73.2819 | 73.3011 | +0.0192 | no / no |
| ctxPredictedEighteen | 20 | 19.7923 | 19.7923 | 19.8565 | +0.0642 | no / no |
| ctxPredictedTwentyone | 60 | 60.3661 | 60.3661 | 60.4589 | +0.0928 | no / no |
| ctxPredictedTwentyfive | 29 | 29.2338 | 29.2338 | 29.1458 | -0.0880 | no / no |
| ctxPredictedThirtythree | 53 | 53.3691 | 53.3691 | 53.3831 | +0.0140 | no / no |
| ctxHarmonySmoothedEighteen | 18 | 17.6641 | 17.6641 | 17.7214 | +0.0573 | no / no |
| ctxHarmonySmoothedTwentyone | 63 | 63.1702 | 63.1702 | 63.2673 | +0.0971 | no / no |
| ctxHarmonySmoothedTwentyfive | 27 | 27.2248 | 27.2248 | 27.1429 | -0.0819 | no / no |
| ctxHarmonySmoothedThirtythree | 54 | 54.4707 | 54.4707 | 54.4850 | +0.0143 | no / no |
| surveyOneEighteen | 22 | 22.0748 | 22.0748 | 22.1464 | +0.0716 | no / no |
| surveyOneTwentyone | 67 | 66.6767 | 66.6767 | 66.7792 | +0.1025 | no / no |
| surveyOneTwentyfive | 37 | 36.6725 | 36.6725 | 36.5621 | -0.1104 | no / no |
| surveyOneThirtythree | 57 | 56.9868 | 56.9868 | 57.0018 | +0.0150 | no / no |
| surveyThreeEighteen | 28 | 27.9569 | 27.9569 | 28.0477 | +0.0907 | no / no |
| surveyThreeTwentyone | 74 | 73.7275 | 73.7275 | 73.8408 | +0.1134 | no / no |
| surveyThreeTwentyfive | 43 | 43.4519 | 43.4519 | 43.3211 | -0.1308 | no / no |
| surveyThreeThirtythree | 61 | 61.3840 | 61.3840 | 61.4002 | +0.0161 | no / no |
| surveyTenEighteen | 38 | 37.8643 | 37.8643 | 37.9872 | +0.1229 | no / no |
| surveyTenTwentyone | 80 | 79.9520 | 79.9520 | 80.0749 | +0.1229 | no / no |
| surveyTenTwentyfive | 56 | 56.2616 | 56.2616 | 56.0923 | -0.1693 | no / no |
| surveyTenThirtythree | 66 | 66.4368 | 66.4368 | 66.4542 | +0.0174 | no / no |
| ctxEnvironmentAxesEighteen | 18 | 17.9918 | 17.9918 | 18.0502 | +0.0584 | no / no |
| ctxEnvironmentAxesTwentyone | 65 | 65.1474 | 65.1474 | 65.2476 | +0.1002 | no / no |
| ctxEnvironmentAxesTwentyfive | 25 | 24.8517 | 24.8517 | 24.7770 | -0.0748 | no / no |
| ctxEnvironmentAxesThirtythree | 54 | 54.2652 | 54.2652 | 54.2794 | +0.0142 | no / no |
| ctxProgramsEighteen | 17 | 17.0951 | 17.0951 | 17.1505 | +0.0555 | no / no |
| ctxProgramsTwentyone | 54 | 54.3535 | 54.3535 | 54.4370 | +0.0836 | no / no |
| ctxProgramsTwentyfive | 27 | 27.2774 | 27.2774 | 27.1953 | -0.0821 | no / no |
| ctxProgramsThirtythree | 53 | 52.9609 | 52.9609 | 52.9748 | +0.0139 | no / no |
| tumorLevelEighteen | 28 | 27.6428 | 27.6428 | 27.7325 | +0.0897 | no / no |
| tumorLevelTwentyone | 63 | 62.9638 | 62.9638 | 63.0606 | +0.0968 | no / no |
| tumorLevelTwentyfive | 50 | 49.8551 | 49.8551 | 49.7050 | -0.1500 | no / no |
| tumorLevelThirtythree | 40 | 40.1952 | 40.1952 | 40.2057 | +0.0105 | no / no |
| neighborMeanFifteenEighteen | 16 | 16.1026 | 16.1026 | 16.1549 | +0.0523 | no / no |
| neighborMeanFifteenTwentyone | 69 | 68.6576 | 68.6576 | 68.7632 | +0.1056 | no / no |
| neighborMeanFifteenTwentyfive | 28 | 28.4869 | 28.4869 | 28.4012 | -0.0857 | no / no |
| neighborMeanFifteenThirtythree | 56 | 56.3390 | 56.3390 | 56.3537 | +0.0148 | no / no |
| neighborMeanFiftyEighteen | 17 | 17.2920 | 17.2920 | 17.3481 | +0.0561 | no / no |
| neighborMeanFiftyTwentyone | 69 | 68.9836 | 68.9836 | 69.0897 | +0.1061 | no / no |
| neighborMeanFiftyTwentyfive | 29 | 29.0014 | 29.0014 | 28.9141 | -0.0873 | no / no |
| neighborMeanFiftyThirtythree | 57 | 56.7632 | 56.7632 | 56.7781 | +0.0149 | no / no |
| graphSageEighteen | 13 | 13.4322 | 13.4322 | 13.4758 | +0.0436 | no / no |
| graphSageTwentyone | 65 | 64.9401 | 64.9401 | 65.0400 | +0.0999 | no / no |
| graphSageTwentyfive | 26 | 26.4900 | 26.4900 | 26.4103 | -0.0797 | no / no |
| graphSageThirtythree | 55 | 55.1345 | 55.1345 | 55.1489 | +0.0145 | no / no |
| graphSageHarmonyEighteen | 15 | 15.2937 | 15.2937 | 15.3433 | +0.0496 | no / no |
| graphSageHarmonyTwentyone | 65 | 65.1194 | 65.1194 | 65.2195 | +0.1001 | no / no |
| graphSageHarmonyTwentyfive | 29 | 29.0427 | 29.0427 | 28.9553 | -0.0874 | no / no |
| graphSageHarmonyThirtythree | 56 | 56.1359 | 56.1359 | 56.1507 | +0.0147 | no / no |
| ridgeTwentyone | 77 | 76.5578 | 76.5578 | 76.6755 | +0.1177 | no / no |
| knnTwentyone | 71 | 71.0202 | 71.0202 | 71.1294 | +0.1092 | no / no |
| mlpTwentyone | 80 | 79.9380 | 79.9380 | 80.0609 | +0.1229 | no / no |
| enviTwentyone | 78 | 78.1962 | 78.1962 | 78.3165 | +0.1202 | no / no |
| tangramTwentyone | 36 | 36.3670 | 36.3670 | 36.4230 | +0.0559 | no / no |
| floorTwentyone | -1 | -1.0099 | -1.0099 | -1.0115 | -0.0016 | no / no |
| allGenesTwentyone | 85 | 85.3546 | 85.3546 | 85.4858 | +0.1312 | no / no |
| stateGenesTwentyone | 39 | 38.7252 | 38.7252 | 38.7848 | +0.0595 | no / no |
| stateGenesRenormalizedTwentyone | 33 | 33.3825 | 33.3825 | 33.4338 | +0.0513 | no / no |
| markerGenesOnlyTwentyone | 83 | 82.7794 | 82.7794 | 82.9067 | +0.1273 | no / no |
| programsAllTwentyone | 17 | 16.5957 | 16.5957 | 16.6212 | +0.0255 | no / no |
| programsNotMarkerTwentyone | -8 | -7.6910 | -7.6910 | -7.7028 | -0.0118 | no / no |
| nucleusAllGenesTwentyone | 39 | 38.7884 | 38.7884 | 38.8481 | +0.0596 | no / no |
| nucleusMarkerGenesTwentyone | 33 | 32.8290 | 32.8290 | 32.8795 | +0.0505 | no / no |
| thinnedAllGenesTwentyone | 63 | 63.0117 | 63.0117 | 63.1086 | +0.0969 | no / no |
| thinnedMarkerGenesTwentyone | 58 | 58.3333 | 58.3333 | 58.4230 | +0.0897 | no / no |
| otCompositionBlockTwentyone | 59 | 58.7943 | 58.7943 | 58.8847 | +0.0904 | no / no |
| otCompositionRandomTwentyone | 73 | 73.4755 | 73.4755 | 73.4841 | +0.0086 | no / no |
| dmWithinMin | 76 | 76.1157 | 76.1157 | 76.1357 | +0.0200 | no / no |
| dmWithinMax | 85 | 85.3546 | 85.3546 | 85.4858 | +0.1312 | no / no |

## Ceilings (block mean over 5 repeats)

| patient | submitted (ceiling.json) | formula route | re-derived | re-derived minus submitted |
|---|---|---|---|---|
| SNU18 | 0.425321 | 0.425321 | 0.423945 | -0.001376 |
| SNU21 | 0.410643 | 0.410643 | 0.410013 | -0.000630 |
| SNU25 | 0.291817 | 0.291817 | 0.292698 | +0.000881 |
| SNU33 | 0.601441 | 0.601441 | 0.601283 | -0.000158 |
