
import os
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients
import shap
from lime import lime_tabular
import json

os.makedirs("runs/xai", exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cpu'  


def saliency_for_state(policy_net, state_tensor, action_index=None):
 
    policy_net.eval()
    if state_tensor.dim() == 1:
        inp = state_tensor.unsqueeze(0).detach().to(device).requires_grad_(True)
    else:
        inp = state_tensor.detach().to(device).requires_grad_(True)

    logits = policy_net(inp) 
    probs_or_q = logits 
    if action_index is None:
        action_index = int(probs_or_q.argmax(dim=1).item())
    score = probs_or_q[0, action_index]
    policy_net.zero_grad()
    if inp.grad is not None:
        inp.grad.zero_()
    score.backward()
    sal = inp.grad.detach().abs().squeeze().cpu().numpy()
    return sal, action_index


def integrated_gradients_attribution(policy_net, state_tensor, target_action=None, baseline=None, n_steps=50):
    
    from captum.attr import IntegratedGradients

    policy_net.eval()
    device_local = next(policy_net.parameters()).device if any(True for _ in policy_net.parameters()) else 'cpu'

    if state_tensor.dim() == 1:
        inp = state_tensor.unsqueeze(0).to(device_local)
    else:
        inp = state_tensor.to(device_local)

    if baseline is None:
        baseline = torch.zeros_like(inp).to(device_local)
    else:
        if baseline.dim() == 1:
            baseline = baseline.unsqueeze(0).to(device_local)
        else:
            baseline = baseline.to(device_local)

    ig = IntegratedGradients(policy_net)

    with torch.no_grad():
        qvals = policy_net(inp)
        if target_action is None:
            target_action = int(qvals.argmax(dim=1).item())

    attributions = ig.attribute(inp, baselines=baseline, target=target_action, n_steps=n_steps)
    return attributions.squeeze(0).cpu().detach().numpy(), target_action


def policy_net_forward_q(x):
    return policy_net_global(x)

policy_net_global = None

def lime_tabular_explanation(policy_net, example_state_np, feature_names=None, class_names=None, training_data_samples=None, num_samples=500):

    policy_net.eval()
    if training_data_samples is None:
        training_data_samples = np.zeros((1, example_state_np.shape[0]))

    explainer = lime_tabular.LimeTabularExplainer(training_data_samples,
                                                  feature_names=feature_names,
                                                  class_names=class_names,
                                                  mode='regression')  
    def predict_fn(x_np):
        with torch.no_grad():
            t = torch.tensor(x_np, dtype=torch.float32, device=device)
            q = policy_net(t).cpu().numpy()  # (N, A)
        return q

    exp = explainer.explain_instance(example_state_np, predict_fn, num_samples=num_samples)
    contributions = {}
    num_actions = policy_net(torch.tensor(example_state_np[None,:], dtype=torch.float32, device=device)).shape[1]
    for a in range(num_actions):
        def predict_col(x_np, col=a):
            return predict_fn(x_np)[:, col]
        exp_a = explainer.explain_instance(example_state_np, predict_col, num_samples=num_samples)
        contributions[a] = exp_a.as_list()  
    return contributions, exp

def shap_explainer_with_checks(policy_net, background_states_np, test_state_np, nsamples_kernel=200):
    import shap
    import numpy as np
    policy_net.eval()

    def model_predict(x_np):
        with torch.no_grad():
            t = torch.tensor(x_np, dtype=torch.float32, device=device)
            out = policy_net(t).cpu().numpy()  
        return out

    test = np.array(test_state_np)[None, :]
    bg = np.array(background_states_np) if background_states_np is not None else np.zeros((10, test.shape[1]))

    try:
        ge = shap.GradientExplainer(model_predict, bg)
        shap_vals = ge.shap_values(test, nsamples=nsamples_kernel)
        expl = ge
        method = "GradientExplainer"
    except Exception as e_ge:
        try:
            de = shap.DeepExplainer(policy_net, torch.tensor(bg, dtype=torch.float32, device=device))
            shap_vals = de.shap_values(torch.tensor(test, dtype=torch.float32, device=device))
            expl = de
            method = "DeepExplainer"
        except Exception as e_de:
            ke = shap.KernelExplainer(model_predict, bg)
            shap_vals = ke.shap_values(test, nsamples=nsamples_kernel)
            expl = ke
            method = "KernelExplainer"

    try:
        shap_list = []
        for sv in shap_vals:
            arr = np.array(sv)
            if arr.ndim == 3:  
                arr = arr.reshape(arr.shape[0], -1)
            if arr.shape[0] == 1 and arr.ndim == 2:
                arr = arr[0]
            shap_list.append(arr)
        shap_array = np.vstack([s if s.ndim==1 else s.flatten() for s in shap_list])
    except Exception:
        shap_array = np.vstack([np.array(s).reshape(-1) for s in shap_vals])

    model_out = model_predict(test)[0]  
    recon_diffs = []
    expected_vals = None
    try:
        expected_vals = expl.expected_value
        for i in range(len(model_out)):
            ev = expected_vals[i] if isinstance(expected_vals, (list, tuple, np.ndarray)) else expected_vals
            shap_sum = np.sum(shap_array[i])
            recon = ev + shap_sum
            recon_diffs.append(float(model_out[i] - recon))
    except Exception:
        for i in range(len(model_out)):
            shap_sum = np.sum(shap_array[i])
            recon_diffs.append(float(model_out[i] - shap_sum))

    extra = {"method": method, "expected_value": expected_vals}
    return shap_array, method, recon_diffs, extra


def save_explanations_to_json(save_path, state_np, chosen_action, saliency, ig, lime_contrib, shap_vals):
    import json, numpy as _np

    def make_serializable(x):
        if x is None:
            return None
        if isinstance(x, dict):
            return x
        if isinstance(x, _np.ndarray):
            return x.tolist()
        try:
            import torch as _torch
            if isinstance(x, _torch.Tensor):
                return x.cpu().detach().numpy().tolist()
        except Exception:
            pass
        if isinstance(x, (list, tuple)):
            out = []
            for el in x:
                out.append(make_serializable(el))
            return out
        try:
            if hasattr(x, "item"):
                return x.item()
        except Exception:
            pass
        try:
            json.dumps(x)
            return x
        except Exception:
            return str(x)

    payload = {
        'state': make_serializable(_np.array(state_np)),
        'chosen_action': int(chosen_action),
        'saliency': make_serializable(saliency),
        'integrated_gradients': make_serializable(ig),
        'lime_contributions': make_serializable(lime_contrib),
        'shap': make_serializable(shap_vals)
    }
    with open(save_path, 'w') as f:
        json.dump(payload, f, indent=2)
