import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torchtuples as tt
from pycox.datasets import metabric
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv

def train_deepsurv_model():
    print("Loading clinical dataset...")
    df_train = metabric.read_df()
    
    
    df_test = df_train.sample(frac=0.2, random_state=42)
    df_train = df_train.drop(df_test.index)
    
    print("Preprocessing data...")
    cols_standardize = ['x0', 'x1', 'x2', 'x3', 'x8']
    cols_leave = ['x4', 'x5', 'x6', 'x7']
    
    # Initialize the scaler
    scaler = StandardScaler()
    
    # Fit on training data and transform both train and test
    x_train_scaled = scaler.fit_transform(df_train[cols_standardize])
    x_test_scaled = scaler.transform(df_test[cols_standardize])
    
    # Extract the unscaled categorical/binary columns
    x_train_leave = df_train[cols_leave].values
    x_test_leave = df_test[cols_leave].values
    
    # Combine the scaled and unscaled columns back together as float32 arrays
    x_train = np.concatenate([x_train_scaled, x_train_leave], axis=1).astype('float32')
    x_test = np.concatenate([x_test_scaled, x_test_leave], axis=1).astype('float32')
    
    # Get the target variables (time of event, and whether the event/death occurred)
    get_target = lambda df: (df['duration'].values, df['event'].values)
    y_train = get_target(df_train)
    durations_test, events_test = get_target(df_test)
    
    # 3. Build the DeepSurv Neural Network
    print("Building the Neural Network...")
    in_features = x_train.shape[1]
    num_nodes = [32, 32] # Two hidden layers with 32 nodes each
    out_features = 1
    batch_norm = True
    dropout = 0.1
    output_bias = False
    
    net = tt.practical.MLPVanilla(in_features, num_nodes, out_features, batch_norm,
                                dropout, output_bias=output_bias)
    
    # 4. Train the Model
    model = CoxPH(net, tt.optim.Adam)
    batch_size = 256
    epochs = 100
    callbacks = [tt.callbacks.EarlyStopping()]
    
    print("Training the model (this may take a moment)...")
    # Wrap validation target in a tuple
    val_target = get_target(df_test)
    val_data = (x_test, val_target)
    
    log = model.fit(x_train, y_train, batch_size, epochs, callbacks, val_data=val_data)
    
    # 5. Evaluate the Model
    print("Evaluating predictions...")
    model.compute_baseline_hazards()
    surv = model.predict_surv_df(x_test)
    
    ev = EvalSurv(surv, durations_test, events_test, censor_surv='km')
    concordance = ev.concordance_td()
    print(f"\nModel Concordance Index (C-Index): {concordance:.4f}")
    print("(A C-Index > 0.5 means the model is better than random guessing at predicting patient survival)")
    
    # 6. Plot the Survival Curve for the first 5 patients in the test set
    surv.iloc[:, :5].plot(title="Predicted Patient Survival Curves")
    plt.ylabel('Probability of Survival S(t | x)')
    plt.xlabel('Time (Months)')
    plt.savefig('survival_curves.png')
    print("Saved survival curves to 'survival_curves.png'")

if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    train_deepsurv_model()