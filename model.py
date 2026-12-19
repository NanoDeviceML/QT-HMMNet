import torch
import torch.nn as nn

HIDDEN_SIZE = 65

class OptimizedAutoencoder(nn.Module):

    def __init__(self, input_size, h_s=HIDDEN_SIZE):
        super(OptimizedAutoencoder, self).__init__()
        self.e1 = nn.Linear(input_size, 256)
        self.ebn1 = nn.BatchNorm1d(256)
        self.t1 = nn.ReLU()
        self.e2 = nn.Linear(256, 128)
        self.ebn2 = nn.BatchNorm1d(128)
        self.t2 = nn.ReLU()
        self.e3 = nn.Linear(128, 128)
        self.ebn3 = nn.BatchNorm1d(128)
        self.t3 = nn.ReLU()
        self.e4 = nn.Linear(128, 64)
        self.t4 = nn.ReLU()
        self.e5 = nn.Linear(64, h_s)
        self.t5 = nn.ReLU()
        self.d1 = nn.Linear(h_s, 64)
        self.dbn1 = nn.BatchNorm1d(64)
        self.a1 = nn.ReLU()
        self.d2 = nn.Linear(64, 128)
        self.dbn2 = nn.BatchNorm1d(128)
        self.a2 = nn.ReLU()
        self.d3 = nn.Linear(128, 128)
        self.dbn3 = nn.BatchNorm1d(128)
        self.a3 = nn.ReLU()
        self.d4 = nn.Linear(128, 256)
        self.dbn4 = nn.BatchNorm1d(256)
        self.a4 = nn.ReLU()
        self.d5 = nn.Linear(256, input_size)
        self.l1 = nn.Linear(h_s, 128)
        self.lbn1 = nn.BatchNorm1d(128)
        self.r1 = nn.ReLU()
        self.l2 = nn.Linear(128, 128)
        self.lbn2 = nn.BatchNorm1d(128)
        self.r2 = nn.ReLU()
        self.l3 = nn.Linear(128, 1)

    def forward(self, x1):
        e = self.e1(x1)
        e = self.ebn1(e)
        e = self.t1(e)
        e2 = self.e2(e)
        e = self.ebn2(e2)
        e = self.t2(e)
        e3 = self.e3(e)
        e = self.ebn3(e3)
        e = self.t3(e3 + e2)
        e = self.e4(e)
        e = self.t4(e)
        encoded = self.e5(e)
        encoded = self.t5(encoded)
        d = self.d1(encoded)
        d = self.dbn1(d)
        d = self.a1(d)
        d = self.d2(d)
        d = self.dbn2(d)
        d = self.a2(d)
        d = self.d3(d)
        d = self.dbn3(d)
        d = self.a3(d)
        d = self.d4(d)
        d = self.dbn4(d)
        d = self.a4(d)
        decoded = self.d5(d)
        r = self.l1(encoded)
        r = self.r1(r)
        r = self.l2(r)
        r = self.r2(r)
        regression = self.l3(r)
        return (encoded, decoded, regression)

class Autoencoder_opt(nn.Module):

    def __init__(self, h_s=HIDDEN_SIZE):
        super(Autoencoder_opt, self).__init__()
        self.h_s = h_s
        self.conv1 = nn.Conv1d(3, 128, kernel_size=2, stride=2, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv1d(128, 64, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv1d(64, 32, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(32)
        self.relu4 = nn.ReLU()
        self.conv5 = nn.Conv1d(32, 1, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm1d(1)
        self.relu5 = nn.ReLU()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(126, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.relu_fc1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.relu_fc2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 64)
        self.bn_fc3 = nn.BatchNorm1d(64)
        self.relu_fc3 = nn.ReLU()
        self.fc4 = nn.Linear(64, h_s)
        self.relu_fc4 = nn.ReLU()
        self.de_fc1 = nn.Linear(h_s, 64)
        self.bn_de_fc1 = nn.BatchNorm1d(64)
        self.relu_de_fc1 = nn.ReLU()
        self.de_fc2 = nn.Linear(64, 128)
        self.bn_de_fc2 = nn.BatchNorm1d(128)
        self.relu_de_fc2 = nn.ReLU()
        self.de_fc3 = nn.Linear(128, 128)
        self.bn_de_fc3 = nn.BatchNorm1d(128)
        self.relu_de_fc3 = nn.ReLU()
        self.de_fc4 = nn.Linear(128, 126)
        self.relu_de_fc4 = nn.ReLU()
        self.deconv1 = nn.ConvTranspose1d(1, 32, kernel_size=1, stride=1, padding=0)
        self.bn_deconv1 = nn.BatchNorm1d(32)
        self.relu_deconv1 = nn.ReLU()
        self.deconv2 = nn.ConvTranspose1d(32, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn_deconv2 = nn.BatchNorm1d(64)
        self.relu_deconv2 = nn.ReLU()
        self.deconv3 = nn.ConvTranspose1d(64, 128, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn_deconv3 = nn.BatchNorm1d(128)
        self.relu_deconv3 = nn.ReLU()
        self.deconv4 = nn.ConvTranspose1d(128, 128, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn_deconv4 = nn.BatchNorm1d(128)
        self.relu_deconv4 = nn.ReLU()
        self.deconv5 = nn.ConvTranspose1d(128, 3, kernel_size=2, stride=2, padding=1)
        self.sigmoid = nn.Sigmoid()
        self.reg_fc1 = nn.Linear(h_s, 64)
        self.relu_reg_fc1 = nn.ReLU()
        self.reg_fc2 = nn.Linear(64, 128)
        self.relu_reg_fc2 = nn.ReLU()
        self.reg_fc3 = nn.Linear(128, 1)
        self.apply(self.weights_init)

    def forward(self, input_dos):
        x1 = self.conv1(input_dos)
        x1 = self.bn1(x1)
        x1 = self.relu1(x1)
        x2 = self.conv2(x1)
        x2 = self.bn2(x2)
        x2 = self.relu2(x2)
        x3 = self.conv3(x2)
        x3 = self.bn3(x3)
        x3 = self.relu3(x3)
        x4 = self.conv4(x3)
        x4 = self.bn4(x4)
        x4 = self.relu4(x4)
        x5 = self.conv5(x4)
        x5 = self.bn5(x5)
        x5 = self.relu5(x5)
        original_shape = x5.shape
        x = self.flatten(x5)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu_fc1(x)
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = self.relu_fc2(x)
        x = self.fc3(x)
        x = self.bn_fc3(x)
        x = self.relu_fc3(x)
        x = self.fc4(x)
        encoded = self.relu_fc4(x)
        reg = self.reg_fc1(encoded)
        reg = self.relu_reg_fc1(reg)
        reg = self.reg_fc2(reg)
        reg = self.relu_reg_fc2(reg)
        regression = self.reg_fc3(reg)
        x = self.de_fc1(encoded)
        x = self.bn_de_fc1(x)
        x = self.relu_de_fc1(x)
        x = self.de_fc2(x)
        x = self.bn_de_fc2(x)
        x = self.relu_de_fc2(x)
        x = self.de_fc3(x)
        x = self.bn_de_fc3(x)
        x = self.relu_de_fc3(x)
        x = self.de_fc4(x)
        x = self.relu_de_fc4(x)
        x = x.view(original_shape)
        x = self.deconv1(x)
        x = self.bn_deconv1(x)
        x = self.relu_deconv1(x)
        x = x + x4
        x = self.deconv2(x)
        x = self.bn_deconv2(x)
        x = self.relu_deconv2(x)
        x = x + x3
        x = self.deconv3(x)
        x = self.bn_deconv3(x)
        x = self.relu_deconv3(x)
        x = x + x2
        x = self.deconv4(x)
        x = self.bn_deconv4(x)
        x = self.relu_deconv4(x)
        x = x + x1
        decoded = self.deconv5(x)
        return (encoded, decoded, regression)

    @staticmethod
    def weights_init(m):
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

class Model_train(nn.Module):

    def __init__(self, structure_model, properties_model, dos_model, h_s=3 * HIDDEN_SIZE):
        super(Model_train, self).__init__()
        self.structure_model = structure_model
        self.properties_model = properties_model
        self.dos_model = dos_model
        self.reg_fc1 = nn.Linear(h_s, 64)
        self.relu_reg_fc1 = nn.ReLU()
        self.reg_fc2 = nn.Linear(64, 128)
        self.relu_reg_fc2 = nn.ReLU()
        self.reg_fc3 = nn.Linear(128, 1)
        self.reg = nn.Linear(4, 1)

    def forward(self, train_x_structure, train_x_properties, train_x_dos):
        (structure_encoded, structure_deconded, structure_regression) = self.structure_model(train_x_structure)
        (properties_encoded, properties_deconded, properties_regression) = self.properties_model(train_x_properties)
        (dos_encoded, dos_deconded, dos_regression) = self.dos_model(train_x_dos)
        x = torch.cat((structure_encoded, properties_encoded, dos_encoded), 1)
        reg = self.reg_fc1(x)
        reg = self.relu_reg_fc1(reg)
        reg = self.reg_fc2(reg)
        reg = self.relu_reg_fc2(reg)
        regression = self.reg_fc3(reg)
        regression_all = self.reg(torch.cat((structure_regression, properties_regression, dos_regression, regression), 1))
        return ((structure_deconded, structure_regression), (properties_deconded, properties_regression), (dos_deconded, dos_regression), regression, regression_all)


from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import Normalizer

def data_read(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)
    json_list = []
    for i in list(data.keys()):
        json_list.append(i)
    csv_id = {}
    E = np.linspace(-1, 1.51, 2014)
    for i in json_list:
        try:
            x1 = np.array(data[i]['dos']['doping']['energy']) - 0.32
            y1 = data[i]['dos']['doping']['dos']
            x2 = np.array(data[i]['dos']['no_doping']['energy']) - abs(data[i]['ChemicalPotential']['no_doping'] - data[i]['ChemicalPotential']['doping'])
            y2 = data[i]['dos']['no_doping']['dos']
            x3 = np.array(data[i]['dos']['doping']['energy']) + 0.32
            y3 = data[i]['dos']['doping']['dos']
            csv_id[i] = np.array([np.interp(E, x1, y1).reshape(1, -1), np.interp(E, x2, y2).reshape(1, -1), np.interp(E, x3, y3).reshape(1, -1)])
        except:
            continue
    return csv_id


def load_data(data_dir=None):
    data_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "data"
    structure = pd.read_csv(data_dir / "structure_feature.csv", index_col=0).fillna(0)
    properties = pd.read_csv(data_dir / "merged_file_x_y.csv", index_col=0)
    dos = data_read(data_dir / "dos.json")
    structural = {direction + "_" + row[0]: np.asarray(row[2:], dtype=float)
                  for row in structure.values for direction in ("x", "y")}
    electronic = {row[0].removesuffix(".hdf5"): np.asarray(row[1:], dtype=float)
                  for row in properties.values}
    dos_ids = {direction + "_" + key.removesuffix(".hdf5")
               for key in dos for direction in ("x", "y")}
    ids = sorted(structural.keys() & electronic.keys() & dos_ids)
    missing = sorted(electronic.keys() - set(ids))
    if missing:
        print(f"Skipped {len(missing)} records missing structure or DOS. First IDs: {missing[:3]}")
    if not ids:
        raise ValueError("No records have all three input modalities")
    structure_x = Normalizer().transform(np.stack([structural[n] for n in ids]))
    properties_x = Normalizer().transform(np.stack([electronic[n] for n in ids]))
    dos_x = np.stack([dos[n[2:] + ".hdf5"].reshape(3, 2014) for n in ids])
    if not all(np.isfinite(x).all() for x in (structure_x, properties_x, dos_x)):
        raise ValueError("Input features contain nonfinite values")
    return {"ids": ids,
            "structure": torch.as_tensor(structure_x, dtype=torch.float32),
            "properties": torch.as_tensor(properties_x, dtype=torch.float32),
            "dos": torch.as_tensor(dos_x, dtype=torch.float32)}


def build_model(structure_size=37, properties_size=26):
    hidden_size = HIDDEN_SIZE
    return Model_train(OptimizedAutoencoder(structure_size, hidden_size),
                       OptimizedAutoencoder(properties_size, hidden_size),
                       Autoencoder_opt(hidden_size), hidden_size * 3)


def load_model(checkpoint=None, device="cpu"):
    checkpoint = Path(checkpoint) if checkpoint is not None else (
        Path(__file__).resolve().parent / "final" / "model1.pkl")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(state["structure_model.e1.weight"].shape[1],
                        state["properties_model.e1.weight"].shape[1])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
