from data import transforms as T

import torch

# def forward(args, i, net, res_n, output_n, data, op_R2D2Net=None, device=None):
#
#     op_R2D2Net.set_uv_imweight(
#     data['uv'].to(device),
#     data['nWimag'].to(device)
#     )
#     mean = data['mean']
#     if args.layers == 1:
#         if i == 0:
#             output = net(torch.cat((res_n, output_n), dim=1))
#
#         else:
#             output = net(torch.cat((output_n, res_n), dim=1)) + output_n
#
#     else:
#         for j in range(args.layers):
#             if j == 0:
#                 output = net[j](torch.cat((res_n.to(device), output_n), dim=1)) + output_n
#             else:
#                 output = net[j](torch.cat((res_tmp, output), dim=1)) + output
#                 del res_tmp
#             if j < (args.layers - 1):
#                 output *= (mean.to(device) + 1e-110)
#                 #res_tmp = op_R2D2Net.gen_res_PSF(data['dirty'], output, PSF=data['PSF_2x_img_size'])
#                 res_tmp = op_R2D2Net.gen_res(data['dirty'], output)
#                 output, mean = T.normalize_instance(output, eps=1e-110)
#                 res_tmp = T.normalize(res_tmp, mean, eps=1e-110)
#     output = torch.clip(output * (mean + 1e-110), min=0, max=None)
#     return output

def forward(args, i, net, res_n, output_n, data, op_R2D2Net=None, device=None):
    mean = data['mean']

    if args.layers == 1:
        if i == 0:
            inp = torch.cat((res_n, output_n), dim=1).to(device)
            output = net(inp)
        else:
            inp = torch.cat((output_n, res_n), dim=1).to(device)
            output = net(inp) + output_n.to(device)

    else:
        if op_R2D2Net is None:
            raise ValueError("op_R2D2Net is required when args.layers > 1")
        op_R2D2Net.set_uv_imweight(
            data['uv'].to(device),
            data['nWimag'].to(device)
        )
        op_R2D2Net.set_PSF(data['psf'].unsqueeze(0), data['barea'])
        for j in range(args.layers):
            if j == 0:
                inp = torch.cat((res_n, output_n), dim=1).to(device)
                output = net[j](inp) + output_n.to(device)
            else:
                inp = torch.cat((res_tmp, output), dim=1).to(device)
                output = net[j](inp) + output.to(device)
                del res_tmp
            # import matplotlib.pylab as plt
            # import matplotlib
            # matplotlib.use('TkAgg')
            # if j == 6:
            #     plt.imshow(output.numpy()[0, 0])
            #     plt.show()
            if j < (args.layers - 1):
                # Keep mean dtype unchanged; only affects scale
                output = output * (mean.to(device) + 1e-110)

                # Compute true NUFFT residual
                res_tmp = op_R2D2Net.gen_res(data['dirty'], output)
                # Normalize
                output, mean = T.normalize_instance(output, eps=1e-110)
                res_tmp = T.normalize(res_tmp, mean, eps=1e-110)

    # Finally scale output back by mean
    #if getattr(args, 'positivity', False):
    output = torch.clip(output * (mean + 1e-110), min=0, max=None)
    return output
