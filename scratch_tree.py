import os

def generate_tree(dir_path, prefix=""):
    # Collect entries
    entries = sorted([e for e in os.listdir(dir_path) if not e.startswith('.')])
    
    tree_str = ""
    for i, entry in enumerate(entries):
        path = os.path.join(dir_path, entry)
        is_last = (i == len(entries) - 1)
        connector = "└── " if is_last else "├── "
        
        # Determine the pipe character for the current level
        tree_str += f"{prefix}{connector}{entry}\n"
        
        if os.path.isdir(path):
            extension = "    " if is_last else "│   "
            tree_str += generate_tree(path, prefix + extension)
            
    return tree_str

root = "."
entries = sorted([e for e in os.listdir(root) if not e.startswith('.')])
tree_str = "capstone_project/\n|\n"
for i, entry in enumerate(entries):
    path = os.path.join(root, entry)
    is_last = (i == len(entries) - 1)
    connector = "└── " if is_last else "├── "
    
    tree_str += f"{connector}{entry}\n"
    if os.path.isdir(path):
        extension = "    " if is_last else "│   "
        child_tree = generate_tree(path, extension)
        tree_str += child_tree
        if not is_last:
            tree_str += "|\n"

print(tree_str)
