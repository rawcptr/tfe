import tfe


@tfe.compile
def test(x, w, b):
    return w @ x + b


def main():
    x = tfe.random.normal((4, 4))
    w = tfe.random.normal((4, 4))
    b = tfe.zeros((4, 4))
    test(x, w, b)


if __name__ == "__main__":
    main()
