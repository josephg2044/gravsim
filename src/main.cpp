#include "app.hpp"

#include <exception>
#include <iostream>

using namespace std;

int main() {
    try {
        return run_app();
    } catch (const exception &err) {
        cerr << "Fatal error: " << err.what() << '\n';
    } catch (...) {
        cerr << "Fatal error: unknown exception\n";
    }
    return EXIT_FAILURE;
}
