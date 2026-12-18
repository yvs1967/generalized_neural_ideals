import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==========================================
# 1. Dataset Setup (MNIST Digits)
# ==========================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST Digit Normalization
])

train_dataset = torchvision.datasets.MNIST(root='./data_mnist', train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root='./data_mnist', train=False, transform=transform, download=True)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=256, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)
train_eval_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=256, shuffle=False)

digit_class_names = [f'Digit {i}' for i in range(10)]

# ==========================================
# 2. Deep & Wide FNN Architecture (5 Layers + Dropout)
# ==========================================
class DeepWideFNN(nn.Module):
    def __init__(self):
        super(DeepWideFNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        z1 = self.fc1(x)
        a1 = self.dropout(self.relu(z1))
        z2 = self.fc2(a1)
        a2 = self.dropout(self.relu(z2))
        z3 = self.fc3(a2)
        a3 = self.relu(z3)
        z4 = self.fc4(a3)
        a4 = self.relu(z4)
        out = self.fc5(a4)
        return out, [z1, z2, z3, z4, out]

# Instantiate DeepWideFNN globally
model = DeepWideFNN().to(device)

# ==========================================
# 3. Train Model on MNIST Digits
# ==========================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 8  # Slightly increased epochs for deeper network convergence
print("\n--- Training DeepWideFNN on MNIST Digits ---")
for epoch in range(num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, _ = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {running_loss/total:.4f} | Train Acc: {(correct/total)*100:.2f}%")

model.eval()

# ==========================================
# 4. Output Threshold Map & F_q Neural Codes
# ==========================================
def fit_output_threshold_map(model, data_loader, q=5):
    all_logits = []
    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            _, hidden_layers = model(images)
            out = hidden_layers[-1]  # Output layer logits
            all_logits.append(out.cpu())

    all_logits = torch.cat(all_logits, dim=0).numpy()
    output_bounds = []

    for y in range(10):
        I_min, I_max = all_logits[:, y].min(), all_logits[:, y].max()
        if I_min == I_max:
            I_max += 1e-6
        edges = np.linspace(I_min, I_max, q + 1)
        intervals = [(edges[l], edges[l+1]) for l in range(q)]
        output_bounds.append(intervals)

    return output_bounds

def compute_output_neural_codes(model, data_loader, output_bounds, q=5):
    output_codes = []
    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            _, hidden_layers = model(images)
            out_np = hidden_layers[-1].cpu().numpy()

            batch_codes = []
            for b in range(images.size(0)):
                sample_code = []
                for y in range(10):
                    z_val = out_np[b, y]
                    state = q - 1
                    for l in range(q):
                        a_l, b_l = output_bounds[y][l]
                        if a_l <= z_val <= b_l or (l == q - 1 and z_val >= a_l):
                            state = l
                            break
                    sample_code.append(state)
                batch_codes.append(sample_code)
            output_codes.append(np.array(batch_codes))

    return np.vstack(output_codes)

# ==========================================
# 5. Feature Map Plotting Functions
# ==========================================
def compute_state_red_blue_map(train_dataset, output_codes, class_idx, state_a):
    N = len(train_dataset)
    all_imgs = np.zeros((N, 28, 28), dtype=np.float32)
    for idx in range(N):
        img, _ = train_dataset[idx]
        all_imgs[idx] = img.squeeze(0).numpy()

    neuron_states = output_codes[:, class_idx]
    mask_in_state = (neuron_states == state_a)
    mask_not_in_state = ~mask_in_state

    I_red = np.mean(all_imgs[mask_in_state], axis=0) if np.sum(mask_in_state) > 0 else np.zeros((28, 28))
    I_blue = np.mean(all_imgs[mask_not_in_state], axis=0) if np.sum(mask_not_in_state) > 0 else np.zeros((28, 28))

    diff_map = I_red - I_blue
    max_val = np.max(np.abs(diff_map))
    if max_val > 0:
        diff_map /= max_val

    return diff_map, I_red, I_blue

def plot_digit_output_neuron_features(train_dataset, output_codes, target_digit, q=5):
    N = len(train_dataset)
    all_imgs = np.zeros((N, 28, 28), dtype=np.float32)
    for idx in range(N):
        img, _ = train_dataset[idx]
        all_imgs[idx] = img.squeeze(0).numpy()

    neuron_states = output_codes[:, target_digit]
    red_blue_state_diffs = []
    global_combined_diff = np.zeros((28, 28), dtype=np.float32)

    for a in range(q):
        mask_in_state = (neuron_states == a)
        mask_not_in_state = ~mask_in_state

        I_red = np.mean(all_imgs[mask_in_state], axis=0) if np.sum(mask_in_state) > 0 else np.zeros((28, 28))
        I_blue = np.mean(all_imgs[mask_not_in_state], axis=0) if np.sum(mask_not_in_state) > 0 else np.zeros((28, 28))

        diff_a = I_red - I_blue
        red_blue_state_diffs.append(diff_a)
        global_combined_diff += diff_a * (a - (q // 2))

    max_val = max(np.max(np.abs(d)) for d in red_blue_state_diffs)
    if max_val == 0: max_val = 1.0
    red_blue_state_diffs = [d / max_val for d in red_blue_state_diffs]

    global_max = np.max(np.abs(global_combined_diff))
    if global_max > 0: global_combined_diff /= global_max

    fig, axes = plt.subplots(1, q + 1, figsize=(18, 3.5))

    for a in range(q):
        axes[a].imshow(red_blue_state_diffs[a], cmap='bwr', vmin=-1, vmax=1)
        axes[a].set_title(f"State a = {a}\n[Red: In State | Blue: Not]", fontsize=9, fontweight='bold')
        axes[a].axis('off')

    axes[q].imshow(global_combined_diff, cmap='bwr', vmin=-1, vmax=1)
    axes[q].set_title("Combined Red-Blue\nFeature Map", fontsize=10, fontweight='bold')
    axes[q].axis('off')

    plt.suptitle(
        f"Red-Blue Binary Contrast Features for DeepWideFNN Output Neuron #{target_digit} (Digit '{target_digit}')",
        fontsize=13, y=1.03
    )
    plt.tight_layout()
    plt.show()

# ==========================================
# 6. Detailed Test Evaluation
# ==========================================
def extract_detailed_test_states(model, test_loader, output_bounds, q=5):
    model.eval()
    records = []
    correct_count = 0
    misclassified_count = 0

    with torch.no_grad():
        for idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            out, hidden_layers = model(images)
            logits = hidden_layers[-1]
            preds = torch.argmax(out, dim=1)

            logits_np = logits.cpu().numpy()[0]
            true_lbl = labels.item()
            pred_lbl = preds.item()
            is_correct = (true_lbl == pred_lbl)

            if is_correct:
                correct_count += 1
            else:
                misclassified_count += 1

            sample_code = []
            for y in range(10):
                z_val = logits_np[y]
                state = q - 1
                for l in range(q):
                    a_l, b_l = output_bounds[y][l]
                    if a_l <= z_val <= b_l or (l == q - 1 and z_val >= a_l):
                        state = l
                        break
                sample_code.append(state)

            records.append({
                'Sample_ID': idx,
                'True_Label': true_lbl,
                'Predicted_Label': pred_lbl,
                'Is_Correct': is_correct,
                'True_Neuron_State': sample_code[true_lbl],
                'Predicted_Neuron_State': sample_code[pred_lbl],
                'Full_Output_State_Vector': sample_code,
                'True_Neuron_Logit': logits_np[true_lbl],
                'Predicted_Neuron_Logit': logits_np[pred_lbl]
            })

    df = pd.DataFrame(records)
    total_samples = len(df)
    correct_df = df[df['Is_Correct'] == True]
    misclassified_df = df[df['Is_Correct'] == False]

    print(f"\n==========================================")
    print(f"   DEEPWIDE FNN TEST EVALUATION SUMMARY   ")
    print(f"==========================================")
    print(f"• Total Test Samples Evaluated: {total_samples}")
    print(f"• Correctly Classified Samples: {correct_count} ({(correct_count/total_samples)*100:.2f}%)")
    print(f"• Misclassified Samples       : {misclassified_count} ({(misclassified_count/total_samples)*100:.2f}%)")
    print(f"==========================================\n")

    return df, correct_df, misclassified_df

# ==========================================
# 7. Pipeline Execution Flow
# ==========================================
q_prime = 5
print("\n1. Fitting Output Layer Threshold Bounds...")
output_bounds = fit_output_threshold_map(model, train_eval_loader, q_prime)

print("2. Extracting Neural Codes across Training Set...")
output_codes = compute_output_neural_codes(model, train_eval_loader, output_bounds, q_prime)

print("3. Generating Red-Blue Features for Output Class Neurons...")
plot_digit_output_neuron_features(train_dataset, output_codes, target_digit=3, q=q_prime)
plot_digit_output_neuron_features(train_dataset, output_codes, target_digit=7, q=q_prime)

print("4. Extracting Detailed Test Set Statistics...")
df_all, df_correct, df_misclassified = extract_detailed_test_states(
    model=model, 
    test_loader=test_loader, 
    output_bounds=output_bounds, 
    q=q_prime
)

print("\nProcessing complete!")
