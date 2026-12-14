import polars as pl
import polars.selectors as ps
import numpy as np
import torch
import argparse
import copy
import time
import yaml

from tqdm import tqdm
from pprint import pprint
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

from custom_loss import FocalLoss
from torch.utils.data import DataLoader
from utilities import check_path, balance_df, get_torch_device, load_yaml, set_random_seeds, partition_data

# ============== Global variables ========================
device = get_torch_device()
config_file = "configs/params.yaml"

# ============== Model design ============================
class NNClassifier(torch.nn.Module):
    def __init__(self, num_coordinates, num_classes, n_inner_layers=3, space_function=np.linspace, dropout=0.3, activation=True, activation_function=torch.nn.ReLU):
        super(NNClassifier, self).__init__()
        n_steps     = 2 + n_inner_layers
        self.steps  = space_function(num_coordinates, num_classes, n_steps).astype(int)
        # TODO: A dirty fix, will get back to it later
        self.steps[0]   = num_coordinates
        self.layers = torch.nn.ModuleList()
        self.dropout    = dropout
        self.activation = activation
        self.act_func   = activation_function
        for i in range(n_steps - 1):
            if i != 0:
                self.layers.append(torch.nn.Dropout(p=dropout))
                if activation:
                    self.layers.append(self.act_func())
            self.layers.append(torch.nn.Linear(self.steps[i], self.steps[i+1]))


    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer(out)
        return out

def train_nn_classifier(model, train_dataloader, eval_dataloader, optimizer, num_epochs, loss_fn, learning_rate, verbose=True, device=torch.device("cpu"), early_stop=False, scheduled=True):
    model_tr = copy.deepcopy(model)
    model_tr.train()
    model_tr.to(device)
    optimizer = optimizer(model_tr.parameters(), lr=learning_rate, eps=1e-5)

    # Enable ReduceLROnPlateau with patience smaller than Early Stopping
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    loss_all_epochs = []
    test_acc_all_epochs = []
    grad_norms_all_epochs = []

    best_acc = 0.0
    early_stop_patience = 7
    patience_counter = 0
    best_model_state = None

    if verbose:
        print(f"Epoch [0/{num_epochs}], Loss: N/A, Validation acc: {eval_nn_classifier(model_tr, eval_dataloader, device=device):.4f}%")

    total = len(train_dataloader)

    for epoch in range(num_epochs):
        model_tr.train()
        loss_current_epoch = 0
        grad_norms_epoch = []
        for sentences, labels in tqdm(train_dataloader, total=total, leave=False):
            labels = labels.to(device)
            y_predicted = model_tr(sentences)
            y_predicted = y_predicted.squeeze_()

            loss = loss_fn(y_predicted, labels)

            optimizer.zero_grad()
            loss.backward()
            total_norm = 0.0
            for p in model_tr.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            grad_norms_epoch.append(total_norm)
            optimizer.step()

            loss_current_epoch += loss.item()

        avg_loss = loss_current_epoch / total
        loss_all_epochs.append(avg_loss)
        grad_norms_all_epochs.append(grad_norms_epoch)
        test_acc = eval_nn_classifier(model_tr, eval_dataloader, device=device)
        test_acc_all_epochs.append(test_acc)

        if verbose:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Validation acc: {test_acc:.4f}%")

        if scheduled:
            # Step the scheduler based on validation accuracy
            scheduler.step(test_acc)
        if early_stop:
            # Early Stopping Logic
            if test_acc > best_acc:
                best_acc = test_acc
                patience_counter = 0
                best_model_state = copy.deepcopy(model_tr.state_dict())
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best Test Acc: {best_acc:.4f}%")
                break

    # Restore the best model weights
    if best_model_state is not None:
        model_tr.load_state_dict(best_model_state)

    return model_tr, loss_all_epochs, test_acc_all_epochs, grad_norms_all_epochs

def eval_nn_classifier(model, eval_dataloader, device=torch.device("cpu")):
    model.eval()
    model.to(device)
    with torch.no_grad():
        correct = 0
        total   = 0
        for analogies, labels in eval_dataloader:
            labels      = labels.to(device)
            y_predicted = model(analogies)
            _, label_predicted  = torch.max(y_predicted.data, 1)
            label_predicted     = label_predicted.squeeze()
            total       += labels.size(0)
            correct     += (label_predicted==labels).sum().item()
    accuracy    = 100 * correct / total
    return accuracy

def test_nn_classifier(model, test_analogies):
    model.eval()
    labels_predicted    = []
    with torch.no_grad():
        for analogy in tqdm(test_analogies, desc="Predicting"):
            y_predicted = model(analogy)
            _, label_predicted  = torch.max(y_predicted.data, 0)
            labels_predicted.append(label_predicted.squeeze())
    return labels_predicted

# ============== Utility functions ======================

def init_weights(model):
    if isinstance(model, torch.nn.Linear) or isinstance(model, torch.nn.Conv2d):
        torch.nn.init.xavier_uniform_(model.weight.data)
        model.bias.data.fill_(0.01)
    return


# ============= Global consts ===========================

LOSS_FN = {
    "ce": torch.nn.CrossEntropyLoss(),
    "fl": FocalLoss(gamma=5),
}

# ============= Parameterise the script =================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Try NN classification approaches")
    parser.add_argument("data_dir", type=int, default=3, help="Dataset directory")
    parser.add_argument("--type", type=list, default=["a", "w", "s"], help="Notion to learn")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for data loader")
    parser.add_argument("--export_path", type=str, default="trained_models/pac/ff/", help="Export model path")
    args = parser.parse_args()

# ============== Real good amazing superb code ===========
    # A friendly reminder
    print("Revving up...")
    # For reproduction purposes
    random_state        = 14
    set_random_seeds(seed=random_state)
    
    # Train set is shuffled
    df_in       = pl.read_csv(args.data_dir).filter(pl.col("qtype").is_in(args.type))
    df          = df_in.select(df_in.columns[2:]) # Ignore the descriptive variables
    df          = df.sample(fraction=1, shuffle=True, seed=random_state)
    portions    = np.linspace(0, df.height, 11, dtype=int)
    df_train    = df[portions[0]:portions[8]]
    df_train    = balance_df(df_train, on="label", oversample=False).sample(fraction=1, shuffle=True, seed=random_state)
    X_train     = df_train.select(df.columns[:-1]).to_torch(dtype=pl.Float32)
    y_train     = df_train.select(df.columns[-1:]).to_torch().squeeze()
    # Dev is dev
    df_dev      = df[portions[8]:portions[9]]
    X_eval      = df_dev.select(df.columns[:-1]).to_torch(dtype=pl.Float32).to(device)
    y_eval      = df_dev.select(df.columns[-1:]).to_torch().squeeze().to(device)
    eval_set    = list(zip(X_eval,y_eval))
    # Testing
    df_test     = df[portions[9]:portions[-1]]
    X_test      = df_test.select(df.columns[:-1]).to_torch(dtype=pl.Float32).to(device)
    y_test      = df_test.select(df.columns[-1:]).to_torch().squeeze()
    # TODO: PArameterise
    arg_n_checkpoints   = 1
    arg_loss_fn = "ce"
    # Instantiate model
    num_classes = 2
    num_coordinates = X_eval.shape[1]
    configs     = load_yaml(config_file)[int(args.n_players)]
    nils        = configs["nils"]
    spfs        = [np.linspace]
    dropouts    = configs["dropouts"]
    activations = [configs["activations"]]
    act_funcs   = [torch.nn.ReLU] # Optimal, DO NOT CHANGE
    # Activate debugging mode
    torch.autograd.set_detect_anomaly(True)

    # Hyperparameters  
    batch_size  = args.batch_size
    n_epochs    = configs["n_epochs"]
    learning_rate   = float(configs["learning_rate"])
    loss_fn     = LOSS_FN[arg_loss_fn]
    
    #   and data for evalidation
    eval_dataloader = DataLoader(eval_set, batch_size=batch_size)
    # Results for comparison
    model_results   = dict()
    
    scenario    = "".join(args.type)
    # Actual training
    for nil in nils:
        for spf in spfs:
            for dropout in dropouts:
                for activation in activations:
                    for act_func in act_funcs:
                        start_time  = time.perf_counter()
                        torch.manual_seed(random_state)
                        np.random.seed(random_state)
                        # Reinstantiate the optimiser
                        optimizer   = torch.optim.Adam
                        # For model exports
                        # ...
                        model_name  = f"model_{nil}_geomspace_{dropout}"
                        # Now get back to the real business
                        # For tracking the training process across checkpoints
                        training_stats  = list()
                        model       = NNClassifier(num_coordinates, num_classes, n_inner_layers=nil, 
                                                space_function=spf, dropout=dropout, activation=activation,
                                                activation_function=act_func)
                        model.apply(init_weights)
                        # Model for the initial training
                        trained_model   = copy.deepcopy(model)
                        # Print number of params
                        print("Total number of parameters: ", 
                            sum(p.numel() for p in model.parameters()))
                        #   2. Create the indices for the data portions
                        indices    = np.linspace(0, X_train.shape[0], arg_n_checkpoints+1, dtype=int)
                        for i in range(arg_n_checkpoints):
                            print(f"At checkpoint {i+1}/{arg_n_checkpoints}")
                            onset   = indices[i]
                            offset  = indices[i+1]
                            print(f"Currently working on the portion from {onset} to {offset}...")
                            X_p_train   = X_train[onset:offset].to(device)
                            y_p_train   = y_train[onset:offset].to(device)
                            train_p_set = list(zip(X_p_train,y_p_train))
                            # Create dataloader and ignore the last batch
                            train_dataloader    = DataLoader(train_p_set, batch_size=batch_size, drop_last=True)
                            # Train the created model
                            trained_model, loss_total, test_acc_total, grad_norms_total   = train_nn_classifier(trained_model, 
                                                                                              train_dataloader, 
                                                                                              eval_dataloader, 
                                                                                              optimizer, 
                                                                                              n_epochs, 
                                                                                              loss_fn, 
                                                                                              learning_rate, 
                                                                                              verbose=True, 
                                                                                              device=device,
                                                                                              early_stop=False,
                                                                                              scheduled=False,
                                                                                              )
                            stat_record = {
                                "checkpoint": i,
                                "losses"    : loss_total,
                                "accuracy"  : test_acc_total,
                                "grad_norms":grad_norms_total,
                            }
                            training_stats.append(stat_record)
                        end_time    = time.perf_counter()
                        exec_time   = end_time - start_time
                        if args.export_path:
                            ds_name     = f"tending_{args.n_players}"
                            model_path  = f"{args.export_path}{ds_name}/{arg_loss_fn}/{scenario}/{model_name}/"
                            check_path(model_path)
                            torch.save(trained_model.state_dict(), model_path + "model.pt")
                        # if arg_export:
                            pl.DataFrame(training_stats).write_json(model_path + "stats.json")
                        avg_loss= np.average(loss_total[-int(n_epochs/4):])
                        # Move the eval tensors to the device
                        y_pred  = test_nn_classifier(trained_model, X_test)
                        y_pred  = [item.item() for item in y_pred]
                        # print(classification_report(y_test, y_pred, labels=[0,1], digits=4))
                        model_results[model_name]   = (precision_recall_fscore_support(y_test, y_pred, labels=[0,1], average="binary"), 
                                                       accuracy_score(y_test, y_pred),
                                                       exec_time,
                                                       avg_loss.item(),
                                                       )
    # Sort models by validation loss
    sorted_results = sorted(model_results.items(), key=lambda item: item[1][-1], reverse=False)
    print("\n" + "="*40)
    print("Models ranked by training loss (least to most)")
    print("="*40)
    pprint(sorted_results)        
