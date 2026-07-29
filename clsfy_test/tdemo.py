import torch
from PIL import Image
from config import Configuration as cfg




def predict(model_path, img_path):
    """
    this function will predict the class of the image, return a String
    :param model_path: model path
    :param img_path: image path
    :return: prediction result
    """
    model = torch.load(model_path, weights_only=False)
    weights = cfg.weights
    transform = weights.transforms()
    rgb_img = Image.open(img_path).convert('RGB')

    img = transform(rgb_img)
    img = img.unsqueeze(0)
    print(img.shape)

    with torch.no_grad():
        img = img.to(cfg.device)
        output = model(img)
        pred_res = torch.argmax(output, 1)

        # change label dict k,v order
        label_dict = {v: k for k, v in cfg.label_dict.items()}
        pred_target = label_dict[pred_res.item()]

        return f'The prediction result is: {pred_target}'




if __name__ == '__main__':
    result = predict('../train/mask_efficientnet_v2.pth', 'test_imgs/ChatGPT Image _with_mask.png')
    print(result)




