# Evaluation Results

## Model Type: MLP

### Feature Type: MFCC

**Training metrics and per-class recall**

```
Validation accuracy: 0.774
Validation macro-F1: 0.683
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.835616
one         0.778000
two         0.780000
three       0.824000
four        0.810000
five        0.570000
six         0.908714
seven       0.839623
eight       0.858407
nine        0.707692
point       0.567568
negative    0.822222
plus        0.875000
minus       0.666667
times       0.728707
divide      0.636364
power       0.871486
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       183    1    8      0     4     0    2      9      1     0      0   
one          0  389   10      5    26     2    1      2      2    19     25   
two          8   14  390     28    27     0    5     14      9     2      1   
three        0    1   28    412     4     2    3     16     15     4      8   
four         1   25    5      3   405     6    0     15      2     2     14   
five         2   18    1     11    13   285    5     22      1    39     31   
six          1    0    5      6     5     1  438      1     13     0      0   
seven        4    6   11      9    11     6    0    356      2    11      3   
eight        0    2    7     14     2     0    6      0    291     1      2   
nine         2   20    2      9     0     5    0      5      3   230      9   
point        0   48    4      8    13    15    1      1      2    23    189   
negative     0    0    0      0     0     0    0      0      4     0      0   
plus         0    0    0      0     0     0    0      0      1     0      1   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        0    2    1      7     1    18    3      6      5     9     12   
divide       0    1    0      1     0     0    0      0      0     2      0   
power        0    8    0      1     6     6    0      0      0     5      3   

          negative  plus  minus  times  divide  power  
zero             2     0      0      0       9      0  
one              3     2      0      2       2     10  
two              0     0      0      0       1      1  
three            4     0      0      1       2      0  
four             0     2      0      0       3     17  
five             2     7      1     15       9     38  
six              0     7      0      2       3      0  
seven            2     0      0      2       0      1  
eight            9     3      0      2       0      0  
nine            13     1      2     14       3      7  
point            2     4      8      7       1      7  
negative        37     0      1      3       0      0  
plus             0    14      0      0       0      0  
minus            0     0      2      1       0      0  
times            2     6      9    231       0      5  
divide           0     0      0      0       7      0  
power            0     1      0      0       2    217
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved mlp model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_mlp.joblib
```

### Feature Type: Time Domain

**Training metrics and per-class recall**

```
Validation accuracy: 0.494
Validation macro-F1: 0.413
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.570776
one         0.566000
two         0.620000
three       0.256000
four        0.406000
five        0.346000
six         0.792531
seven       0.594340
eight       0.519174
nine        0.603077
point       0.303303
negative    0.311111
plus        0.625000
minus       0.333333
times       0.432177
divide      0.636364
power       0.409639
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       125    1    4      5     6     2    0     14      1    22      6   
one          0  283   18      2     6     0    2      2     40    81     44   
two          7   27  310     46    48     4    9     14     18     2      9   
three       26   39   87    128    96    20    6     16     14    11     18   
four        12   31   33     74   203    37    3     25     25    10     15   
five        14   17    3     17    42   173    6     27     28    13     63   
six          1    0    6      3     0     3  382      5      4     0      5   
seven       49   10   13     14    25    22    2    252      3     5     13   
eight        3   23    6      5     5    16    4      1    176     6     37   
nine        12   49    0      0     2    11    0      0      2   196     10   
point        6   42    9     20     4    18    0      3     31    14    101   
negative     3    1    0      0     0     0    0      0      3     3      3   
plus         0    0    0      0     0     0    2      0      2     0      1   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        2    4    1      4     1    32    3      1     19     6     16   
divide       0    0    0      2     0     0    0      0      0     1      0   
power        8   10    0      9    10    15    0      1      2    42     32   

          negative  plus  minus  times  divide  power  
zero             3     0      0      0      15     15  
one              5     0      1      2       6      8  
two              0     0      0      0       0      6  
three            3     1      1      1      12     21  
four             1     0      0      1      16     14  
five            11     8      1     21      21     35  
six              0    65      0      8       0      0  
seven            1     0      0      0       1     14  
eight            5    29      7     14       1      1  
nine             8     1      1      3       4     26  
point           15    14      9     13      19     15  
negative        14     0      7      4       2      5  
plus             0    10      1      0       0      0  
minus            0     0      1      2       0      0  
times           11    11     36    137       9     24  
divide           1     0      0      0       7      0  
power            7     0      0      3       8    102
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved mlp model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_time_domain_mlp.joblib
```

### Feature Type: Global Frequency

**Training metrics and per-class recall**

```
Validation accuracy: 0.366
Validation macro-F1: 0.303
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.223744
one         0.346000
two         0.468000
three       0.426000
four        0.418000
five        0.222000
six         0.562241
seven       0.257075
eight       0.625369
nine        0.313846
point       0.147147
negative    0.311111
plus        0.625000
minus       0.000000
times       0.252366
divide      0.363636
power       0.349398
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero        49    6   20     13     6     8    9     32      2     8      5   
one         13  173   29      8    41    15    1      3      2    44     27   
two         33   20  234     50    24     3   30     10     30    10      4   
three       45    6   80    213     2     6    9      7     46    16      3   
four        20   87   26      8   209    15    1     24      5     7     12   
five        24   37    3      3    28   111    0     14      1    37     27   
six         19    0   45      6     2     0  271     57     29     0      2   
seven       59    7   23      4    35    11   42    109      6     6      7   
eight       13    4   24     17     2     1   13      1    212     3      0   
nine        25   27    9     19     4    25    0      2      1   102     12   
point       14   45   25     13    27    22    7     11      2    30     49   
negative     3    0    6      7     0     0    3      0      8     0      0   
plus         0    0    0      0     0     0    1      1      0     0      0   
minus        0    0    0      0     0     0    1      0      0     0      0   
times       18    5   19      7    11    27   13     31      0    15      3   
divide       0    2    0      0     1     0    0      0      0     2      1   
power        3   31    1      2     9    38    0      4      0    16      8   

          negative  plus  minus  times  divide  power  
zero            20     5      8     17       8      3  
one             13    13      5      9      54     50  
two              8     6     23     10       5      0  
three           51     0      6      7       3      0  
four            14     8      4      4      36     20  
five             9    11      9     26      81     79  
six             11    19     10     11       0      0  
seven           13    34     23     28      16      1  
eight           35     5      4      2       3      0  
nine            19     0      7     13      39     21  
point           11     9      7      8      34     19  
negative        14     0      3      0       1      0  
plus             1    10      1      2       0      0  
minus            0     0      0      2       0      0  
times            3    38     21     80      22      4  
divide           0     1      0      0       4      0  
power            0     2      2      9      37     87
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved mlp model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_global_frequency_mlp.joblib
```

### Feature Type: Combined Time + Frequency

**Training metrics and per-class recall**

```
Validation accuracy: 0.659
Validation macro-F1: 0.568
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.529680
one         0.664000
two         0.734000
three       0.578000
four        0.674000
five        0.434000
six         0.912863
seven       0.695755
eight       0.837758
nine        0.673846
point       0.510511
negative    0.755556
plus        0.687500
minus       0.333333
times       0.599369
divide      0.636364
power       0.642570
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       116    2    6      6     4     2    0     37      0     9      6   
one          0  332   16      6    13     4    0      2      2    33     58   
two          3   20  367     57    20     2    6      7      1     1      9   
three        7    9   75    289    19    10    6     27     21     4     14   
four         4   30   22     20   337    17    1     14      2     3     23   
five         6   22    3     15    37   217    2     23      3    16     67   
six          0    0    4      5     1     0  440      3     10     0      5   
seven       24    8   16     17    22    14    3    295      0     2     14   
eight        1    9    4     16     0     0    3      0    284     2     10   
nine         6   37    0      5     0     3    0      3      2   219     13   
point        1   28   12     15     5    14    2      3     10    11    170   
negative     1    0    0      0     0     0    0      0      6     0      2   
plus         0    1    0      0     0     0    1      0      1     0      1   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        2    0    2      9     5    23    0      0      6     4     30   
divide       0    1    0      0     0     0    0      0      0     0      2   
power        3   15    0      2    14    16    0      2      0    11     12   

          negative  plus  minus  times  divide  power  
zero            10     0      0      5       7      9  
one              4     0      2      2       3     23  
two              1     3      0      0       1      2  
three           13     0      0      1       4      1  
four             0     1      0      0       1     25  
five             2     2      1     17      18     49  
six              2     8      0      3       1      0  
seven            3     0      0      1       1      4  
eight            6     2      2      0       0      0  
nine            10     0      1      4       5     17  
point           13    10      3     11      14     11  
negative        34     0      0      1       1      0  
plus             0    11      1      0       0      0  
minus            0     0      1      2       0      0  
times            2    10     14    190       7     13  
divide           0     0      0      0       7      1  
power            0     0      0      5       9    160
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved mlp model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_combined_time_frequency_mlp.joblib
```

## Model Type: Random Forest

### Feature Type: MFCC

**Training metrics and per-class recall**

```
Validation accuracy: 0.675
Validation macro-F1: 0.572
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.735160
one         0.702000
two         0.702000
three       0.652000
four        0.674000
five        0.452000
six         0.863071
seven       0.681604
eight       0.828909
nine        0.609231
point       0.453453
negative    0.822222
plus        0.875000
minus       0.000000
times       0.665615
divide      0.272727
power       0.799197
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       161    2    8      3     6     0    0     15      0     1      0   
one          0  351   16      4    16     6    0      0      2    25     38   
two          6   37  351     31    16     1    6     32      9     2      3   
three        5    4   45    326     6     9    4     40     29     3     10   
four         9   45   20      2   337     9    1     19      2     0     15   
five         2   26    5      7    25   226    8     23      1    37     33   
six          5    0   13      8     1     4  416      4      9     0      2   
seven       34    4    8     13    13    25    2    289      2    12      6   
eight        0    9    9      8     2     2    8      0    281     2      0   
nine         6   22    2      5     1    13    0      1      6   198     26   
point        2   41    5      5    14    24    3      1      2    23    151   
negative     0    0    0      0     0     0    0      0      3     2      0   
plus         0    1    0      0     0     0    0      0      1     0      0   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        0    1    4      4     2    28    5      5      2    13     16   
divide       1    2    0      0     0     0    0      0      0     4      0   
power        4   10    0      0    11    11    0      3      0     4      3   

          negative  plus  minus  times  divide  power  
zero             8     0      0      0       5     10  
one              5     2      0      0       0     35  
two              1     0      0      0       1      4  
three           14     0      0      3       2      0  
four             1     1      0      0       4     35  
five             3    12      0     25      14     53  
six              2    11      0      6       1      0  
seven            8     1      0      0       3      4  
eight            7     7      0      4       0      0  
nine            11     2      0      4      11     17  
point            6    13      2     23       4     14  
negative        37     0      1      2       0      0  
plus             0    14      0      0       0      0  
minus            0     0      0      3       0      0  
times            7     7      2    211       1      9  
divide           1     0      0      0       3      0  
power            0     0      0      0       4    199
```

**Feature importance**

*No textual output captured.*

**Model save**

```
Saved random_forest model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_mfcc_random_forest.joblib
```

### Feature Type: Time Domain

**Training metrics and per-class recall**

```
Validation accuracy: 0.496
Validation macro-F1: 0.419
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.529680
one         0.598000
two         0.578000
three       0.284000
four        0.346000
five        0.348000
six         0.846473
seven       0.632075
eight       0.477876
nine        0.473846
point       0.309309
negative    0.377778
plus        0.750000
minus       0.333333
times       0.517350
divide      0.545455
power       0.493976
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       116    3    1      3     6     7    0     18      0    18      5   
one          0  299   10      3     2     2    0      0     46    51     45   
two          7   39  289     63    35     4    2     24     12     3     15   
three       18   36   69    142   105    29    3     22     15     9     14   
four        14   37   29     98   173    39    0     20     26     9     18   
five        19   19    3     19    40   174   16     29     23    11     53   
six          1    0    3      6     1     2  408      5      9     0      2   
seven       46   12    1     15    18    16    4    268      3     4     11   
eight        2   24    4      7     6    14    7      0    162     3     44   
nine        21   49    1      1     0    12    0      0      4   154     12   
point        7   37    4     17    10    18    1      1     33    18    103   
negative     3    0    0      0     0     0    0      0      0     7      1   
plus         0    1    0      1     0     0    0      0      2     0      0   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        1    5    0      7     4    26    6      0     10    11     14   
divide       1    1    0      1     0     0    0      0      0     0      1   
power        9   11    0      9    13    16    0      2      5    27     21   

          negative  plus  minus  times  divide  power  
zero             7     0      0      0      14     21  
one             17     1      0      1       5     18  
two              1     0      0      0       0      6  
three            3     2      1      5       5     22  
four             4     0      0      0       7     26  
five            16     6      1     29       6     36  
six              1    40      1      3       0      0  
seven            4     0      0      1       0     21  
eight            4    34      0     23       0      5  
nine            21     1      1      2       3     43  
point           24    13      3     18       5     21  
negative        17     0      1      9       3      4  
plus             0    12      0      0       0      0  
minus            0     1      1      1       0      0  
times           13    16     12    164       5     23  
divide           1     0      0      0       6      0  
power            5     1      0      2       5    123
```

**Feature importance**

*No textual output captured.*

**Model save**

```
Saved random_forest model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_time_domain_random_forest.joblib
```

### Feature Type: Global Frequency

**Training metrics and per-class recall**

```
Validation accuracy: 0.368
Validation macro-F1: 0.293
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.187215
one         0.254000
two         0.452000
three       0.426000
four        0.518000
five        0.228000
six         0.599585
seven       0.268868
eight       0.548673
nine        0.316923
point       0.108108
negative    0.333333
plus        0.312500
minus       0.000000
times       0.312303
divide      0.272727
power       0.429719
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero        41    7   13     15    11    14   10     29      4     5      5   
one          8  127   21      9    89    22    1      5      1    56     21   
two         17    9  226     66    37     6   42     13     22     7     11   
three       28    3   86    213    11     8   13      5     56    16      3   
four        17   45   14      8   259    24    1     22      4     7      7   
five        13   28    3      6    28   114    0     10      2    69     25   
six         21    0   33      6     3     0  289     41     28     0      3   
seven       41    7   15      5    39    18   42    114      5    11      8   
eight       13    4   25     26     5     1   18      7    186     4      3   
nine        11   22    4     22    13    29    0      4      4   103     12   
point       12   49   18     10    37    26    5     12      5    36     36   
negative     1    0    4      3     2     0    3      1     11     1      0   
plus         0    1    0      0     0     0    3      3      0     1      0   
minus        0    0    0      0     0     0    1      1      0     0      0   
times       13    2   13      5     9    39   15     31      3    20      3   
divide       0    3    0      0     1     1    0      0      0     2      0   
power        1   24    2      2    14    39    0      0      0    18      6   

          negative  plus  minus  times  divide  power  
zero            22     5      8     20       7      3  
one             11     9      1     11      36     72  
two             16     3     13     10       1      1  
three           41     0      2      9       3      3  
four            16    10      2      8      16     40  
five             5     9      2     31      48    107  
six              9    24      9     16       0      0  
seven           14    46      9     38       8      4  
eight           36     4      4      3       0      0  
nine            19     0      4     26      18     34  
point           11     9      6      8      23     30  
negative        15     0      1      1       2      0  
plus             1     5      0      2       0      0  
minus            0     0      0      1       0      0  
times            7    31     10     99       9      8  
divide           0     0      0      0       3      1  
power            1     2      0     13      20    107
```

**Feature importance**

*No textual output captured.*

**Model save**

```
Saved random_forest model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_global_frequency_random_forest.joblib
```

### Feature Type: Combined Time + Frequency

**Training metrics and per-class recall**

```
Validation accuracy: 0.625
Validation macro-F1: 0.526
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.547945
one         0.654000
two         0.692000
three       0.570000
four        0.644000
five        0.462000
six         0.883817
seven       0.636792
eight       0.799410
nine        0.624615
point       0.351351
negative    0.755556
plus        0.750000
minus       0.000000
times       0.545741
divide      0.454545
power       0.598394
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       120    2    5      7     7     0    0     25      0     9      4   
one          1  327   21      4     6     9    1      0      4    36     48   
two          9   29  346     72    15     1    2     13      2     0      8   
three       17   15   61    285    22    21    2     17     29     7      6   
four        11   39   14     27   322    25    0     12      3     3     14   
five        11   26    1      9    28   231    3     12      2    23     50   
six          0    1    4      4     4     1  426      5     15     0      0   
seven       44    9    8      8    30    21    4    270      0     4     13   
eight        1   12    4      9     0     0   13      0    271     0      8   
nine        12   34    1      7     0     3    0      0      4   203     10   
point        1   42    7     12    21    27    3      0     12    14    117   
negative     1    0    0      1     0     0    0      0      4     2      1   
plus         0    1    0      1     0     0    1      0      1     0      0   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        2    1    3      7     3    24    5      3      6     7     21   
divide       1    1    0      0     0     0    0      0      0     1      1   
power        3   10    0      2    15    28    0      1      0    18     13   

          negative  plus  minus  times  divide  power  
zero            15     0      0      1      13     11  
one              5     2      0      1       1     34  
two              1     0      0      0       0      2  
three           13     0      0      1       2      2  
four             0     1      0      1       3     25  
five             1     6      1     32      10     54  
six              0    16      1      5       0      0  
seven            4     0      0      0       1      8  
eight           10     5      1      4       1      0  
nine             7     0      1      6       6     31  
point           17    12      1     17      13     17  
negative        34     0      1      1       0      0  
plus             0    12      0      0       0      0  
minus            0     0      0      3       0      0  
times            8    18     13    173       7     16  
divide           0     0      0      0       5      2  
power            0     0      0      3       7    149
```

**Feature importance**

*No textual output captured.*

**Model save**

```
Saved random_forest model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_combined_time_frequency_random_forest.joblib
```

## Model Type: CNN

### Feature Type: Log-Mel

**Training metrics and per-class recall**

```
Validation accuracy: 0.711
Validation macro-F1: 0.644
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.771689
one         0.830000
two         0.756000
three       0.666000
four        0.520000
five        0.664000
six         0.914938
seven       0.733491
eight       0.808260
nine        0.529231
point       0.414414
negative    0.911111
plus        0.812500
minus       0.666667
times       0.779180
divide      0.636364
power       0.843373
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       169    1   10      0     7     0    1     13      1     0      0   
one          0  415    4      2     2    15    1      0      4    14     12   
two          4   47  378     20    17     3    5     11      4     1      0   
three        0   19   37    333     4    20    6     19     27    10      4   
four         5   67   28      8   260    31    2     16      0     0     14   
five         1   29    2      5     7   332    6     14      1    14     15   
six          0    3    3      5     1     7  441      2      8     0      1   
seven        3    3   17     18    10    30    6    311      0     7      0   
eight        0   15   10      6     0     1    9      1    274     1      0   
nine         0   43    7      7     0    27    0      0      2   172      9   
point        0   54    3      6     3    56    3      0      2    18    138   
negative     1    0    0      0     0     0    0      0      3     0      0   
plus         0    1    0      0     0     0    2      0      0     0      0   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        0    2    0      5     0    29    1      3      4     4      8   
divide       0    3    0      0     0     0    0      0      0     0      0   
power        0   13    0      0     3    13    0      2      0     1      1   

          negative  plus  minus  times  divide  power  
zero             1     0      0      0       5     11  
one              2     2      1      4       5     17  
two              2     0      0      0       0      8  
three           15     0      1      4       1      0  
four             0     0      0      0       8     61  
five             5     2      1     16       9     41  
six              3     2      2      4       0      0  
seven            2     0      0      1       0     16  
eight           11     2      1      7       0      1  
nine             8     0      4     10      16     20  
point            4     1      1     27       7     10  
negative        41     0      0      0       0      0  
plus             0    13      0      0       0      0  
minus            0     1      2      0       0      0  
times            2     2      1    247       0      9  
divide           1     0      0      0       7      0  
power            1     0      0      1       4    210
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved cnn model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_cnn.joblib
```

### Feature Type: Frame Frequency

**Training metrics and per-class recall**

```
Validation accuracy: 0.791
Validation macro-F1: 0.745
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

```
zero        0.844749
one         0.788000
two         0.842000
three       0.720000
four        0.730000
five        0.730000
six         0.923237
seven       0.827830
eight       0.852507
nine        0.720000
point       0.672673
negative    0.911111
plus        0.937500
minus       0.666667
times       0.798107
divide      0.727273
power       0.847390
Name: recall, dtype: float64
```

**Confusion matrix**

```
          zero  one  two  three  four  five  six  seven  eight  nine  point  \
zero       185    0   11      0     3     0    1      6      0     0      0   
one          2  394   16      1     9     6    2      0      4    26     16   
two          3   18  421     12    21     6    2      0      2     1      5   
three        3   12   33    360     7    36    1      5     14     3     20   
four         3   30   22     20   365    22    3      1      0     0      8   
five         0   21    1     13     9   365    1      4      2    29     18   
six          0    1    5      6     1     7  445      0      7     0      5   
seven       13    6   16      6     3    11    3    351      0     0      1   
eight        0   10    8      7     0     2    4      0    289     5      7   
nine         1   43    2      0     0    10    0      0      6   234      8   
point        0   29    6      5     7    33    0      3      3    10    224   
negative     1    0    0      0     0     0    0      1      1     0      0   
plus         0    0    0      0     0     0    0      0      1     0      0   
minus        0    0    0      0     0     0    0      0      0     0      0   
times        0    3    0      2     2    26    3      2      4     2      7   
divide       0    3    0      0     0     0    0      0      0     0      0   
power        0   13    2      0     3     9    0      0      0     1      1   

          negative  plus  minus  times  divide  power  
zero             0     0      0      2       1     10  
one              2     0      1      3       2     16  
two              1     0      0      0       0      8  
three            0     0      0      1       3      2  
four             1     0      0      0       3     22  
five             0     2      0     10       3     22  
six              0     1      0      4       0      0  
seven            3     0      0      2       1      8  
eight            4     2      0      0       1      0  
nine             3     0      1      2       6      9  
point            1     0      0      3       6      3  
negative        41     0      0      1       0      0  
plus             0    15      0      0       0      0  
minus            1     0      2      0       0      0  
times            3     2      2    253       0      6  
divide           0     0      0      0       8      0  
power            0     0      0      1       8    211
```

**Feature importance**

```
Feature importances are available for the Random Forest option only.
```

**Model save**

```
Saved cnn model to /tmp/opencode/spoken-calc-evaluation-se4njpzy/models/tier1_frame_frequency_cnn.joblib
```
