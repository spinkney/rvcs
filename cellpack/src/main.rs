use clap::Parser;

fn main() {
    let cli = cellpack::cli::Cli::parse();
    if let Err(err) = cellpack::cli::run(cli) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
