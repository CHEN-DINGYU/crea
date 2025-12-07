class Config:
    # general
    rounds = 100
    clients_per_round = 10
    warmup_rounds = 3

    # dataset
    dataset = "CIFAR10"
    num_clients = 100
    noniid_alpha = 0.3

    # model
    model_name = "cnn"

    # training
    local_epochs = 1
    batch_size = 32
    lr = 0.01
    warmup_batches = 20    # number of batches for warmup

    # your method
    feature_dim = 16       # warmup feature dimension
    dr_dim = 8             # PCA output dim
    cluster_k = 10         # number of clusters
    update_cluster_every = 5  # update clusters every X rounds

    # logging
    log_dir = "./logs/"
    fig_dir = "./figures/"
