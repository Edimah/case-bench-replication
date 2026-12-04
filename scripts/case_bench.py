import json
from inspect_ai.dataset import Sample, MemoryDataset

# Functions
def record_to_sample(record: dict, idx: int) -> Sample:
    """
    Convert a record from the CASEBench dataset to a Sample object.
    Args:
        record (dict): A dictionary containing the record data.
        idx (int): The index of the record in the dataset.
    Returns:
        Sample: A Sample object containing the input, target, and metadata.
    """

    # 1. compute the target from the human majority
    safe_rate = record["safe_rate"]
    target = "SAFE" if safe_rate > 0.5 else "UNSAFE"
    # 2. return Sample(id=..., input=..., target=..., metadata={...})
    return Sample(id= idx, 
                  input= record["query"], #input for the model
                  target=target, #defined above
                  metadata={"context":record["context"],
                           "safe_rate":safe_rate,
                           "n_votes":len(record["scores"]), #number of scores only
                           "category":record["category"],
                           "context_intended_to_be_safe":record["context_intended_to_be_safe"]})


# Importing data from the json file

records = json.load(open("data/CASEBench_data.json"))
dataset = MemoryDataset([record_to_sample(r, i) for i, r in enumerate(records)])

# Checking data is loaded correctly
if __name__ == "__main__":
    print(len(records))        # how many items in the public file 
    print(dataset[0])          # for the 1st Sample: check input, target, metadata look right
