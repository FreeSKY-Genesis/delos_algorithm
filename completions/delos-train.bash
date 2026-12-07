# bash completion for delos-train
# shellcheck disable=SC2207
#
# Install system-wide:
#   sudo install -D completions/delos-train.bash \
#       /usr/local/share/bash-completion/completions/delos-train
# or source it in the current shell:
#   source completions/delos-train.bash

_delos_train() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts="--train-dir --valid-dir --output-dir --config --epochs --batch-size --device --set --quiet -h --help"

    case "${prev}" in
        --train-dir|--valid-dir|--output-dir)
            if declare -F _filedir >/dev/null 2>&1; then
                _filedir -d
            else
                COMPREPLY=( $(compgen -d -- "${cur}") )
            fi
            return 0
            ;;
        --config)
            COMPREPLY=( $(compgen -f -- "${cur}") )
            return 0
            ;;
        --device)
            COMPREPLY=( $(compgen -W "cpu cuda cuda:0" -- "${cur}") )
            return 0
            ;;
        --set)
            COMPREPLY=( $(compgen -W "n_views= input_bins= batch_size= epochs= temperature= lr_contrastive= lr_classifier= device= log_every=" -- "${cur}") )
            return 0
            ;;
    esac

    COMPREPLY=( $(compgen -W "${opts}" -- "${cur}") )
    return 0
}

complete -F _delos_train delos-train
