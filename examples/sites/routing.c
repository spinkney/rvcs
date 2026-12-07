int route(int a, int b) {
    int left = a & 1;
    int right = b & 1;
    return left ^ right;
}
