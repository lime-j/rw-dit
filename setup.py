from setuptools import find_packages, setup


def parse_requirements(fname="requirements.txt"):
    reqs = []
    with open(fname, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("-"):
                reqs.append(line)
    return reqs


if __name__ == "__main__":
    setup(
        name="residual-states-dit",
        version="1.0.0",
        description="Reading and Writing Residual States for Diffusion Transformers (ICLR 2027)",
        author="Mingjia Li, Zhao Zhang, Dexiang Hong, Haorui Ji, Hainuo Wang, Yuhui Yuan, Xiaojie Guo",
        url="https://github.com/lime-j/rw-dit",
        long_description=open("README.md", encoding="utf-8").read(),
        long_description_content_type="text/markdown",
        packages=find_packages(
            exclude=("configs", "data", "tools", "tests", "work_dirs", "external")
        ),
        license="Apache-2.0",
        include_package_data=True,
        install_requires=parse_requirements("requirements.txt"),
        zip_safe=False,
    )
